"""Complete unsupervised recovery pipeline for the Latent Concept Model (LCM) binary codebook P and mixing matrix M.

Implements the exact multi-stage procedure that generated the released Qwen3-4B-Base checkpoint
(`W31d_P1b_BlobPruned_P.npz` and `W31d_P1b_BlobPruned_M_ft.npy`) directly from frozen output
embeddings `W`, unlabeled final-layer context activations `C`, and whole-word token indices:

  Stage 0  Spherical K-means seeding + CosGap un-multiplexing expansion + Tapered MacKay EB-ARD EM
           (K = 10,240 -> 15,360 -> 20,480 -> ~13,800 atoms) under the tempered context Gram metric.
  Stage 1  Calibrated CosGap re-expansion back to K = 20,480 + Tapered EB-ARD EM.
  Stage 2  Unsupervised parent-child DAG discovery + Boltzmann TreeGated-DAG EB-ARD EM
           (soft hierarchical prior E_tree(p) = J * sum_{(a->u)} p_u (1 - p_a)).
  Stage 3  Bias-peeled lightly-tempered Cov(C) EM (alpha_sqrt = 0.35, peeling out the 1D mean-context
           direction c_bar) followed by two-phase exact analytical Hybrid KL fine-tuning of M
           (1,800 pure-KL steps + 1,200 KL + off-diagonal Sigma_C coherence steps).
  Stage 4  Post-KL low-variance broad-atom pruning (n_k >= 100 and ||Sigma_C^{1/2} m_k||^2 < 0.25 * median,
           never creating a zero-bit word) + final 700-step analytical Hybrid KL + coherence polish.
"""
from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class RecoveryConfig:
    """Exact hyperparameters for the end-to-end Qwen3-4B-Base LCM codebook recovery pipeline."""

    # Context split (last 10,000 held out: val = [-2048:-1024], test = [-1024:])
    n_holdout_tail: int = 10000
    n_val: int = 1024
    n_test: int = 1024

    # Stage 0: Seed + CosGap expansion -> K=8d MildARD
    k_seed: int = 10240
    kmeans_top_m: int = 12
    kmeans_iters: int = 12
    seed_em_iters: int = 6
    seed_lambda: float = 0.14
    cosgap_n_split: int = 2560
    cosgap_n_fresh: int = 2560
    k_target_expand: int = 20480
    stage0_ard: list[float] = field(default_factory=lambda: [0.0, 12.0, 12.0, 8.0, 4.0, 2.0, 1.0, 0.5])
    stage0_lambda: float = 0.145
    stage0_inner: int = 14

    # Stage 1: Calib13b re-expansion
    stage1_ard: list[float] = field(default_factory=lambda: [0.0, 10.0, 10.0, 6.0, 3.0, 1.5, 0.75, 0.4])
    stage1_lambda: float = 0.185
    stage1_inner: int = 14

    # Stage 2: Boltzmann TreeGated-DAG EB-ARD
    dag_min_count: int = 8
    dag_p_cond_thresh: float = 0.65
    dag_size_ratio: float = 2.2
    stage2_ard: list[float] = field(default_factory=lambda: [0.0, 6.0, 5.0, 3.0, 1.5, 0.75, 0.4, 0.25])
    stage2_j_tree: float = 0.09
    stage2_lambda: float = 0.185
    stage2_t_start: float = 0.015
    stage2_t_end: float = 0.0035
    stage2_inner: int = 14

    # Stage 3: Bias-peeled LightTemp Cov(C) EM + 2-phase Hybrid KL-FT
    alpha_sqrt: float = 0.35
    stage3_ard: list[float] = field(default_factory=lambda: [2.0, 2.0, 1.5, 1.0, 0.5, 0.25])
    stage3_pi0: float = 0.0008
    stage3_inner: int = 16
    stage3_kl_steps_phase1: int = 1800
    stage3_kl_lr_phase1: float = 1.8e-4
    stage3_kl_steps_phase2: int = 1200
    stage3_kl_lr_phase2: float = 8.0e-5
    coherence_weight: float = 2e-3

    # Stage 4: Post-KL low-variance broad-atom pruning + final polish
    prune_size_thresh: int = 100
    prune_var_ratio_thresh: float = 0.25
    stage4_kl_steps: int = 700
    stage4_kl_lr: float = 8.0e-5

    # Compute & reproducibility
    batch_c: int = 128
    chunk_w: int = 4096
    seed: int = 42


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _empty_cache(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.empty_cache()
    elif dev.type == "cuda":
        torch.cuda.empty_cache()


def compute_context_metrics(C_tr: np.ndarray, chunk: int = 32768) -> dict[str, np.ndarray]:
    """Compute empirical context covariance Sigma_C, uncentered Gram G_raw, and tempered PSD metrics."""
    n, d = C_tr.shape
    c_sum = np.zeros(d, dtype=np.float64)
    G_raw = np.zeros((d, d), dtype=np.float64)
    for s in range(0, n, chunk):
        blk = np.asarray(C_tr[s : min(s + chunk, n)], dtype=np.float64)
        c_sum += blk.sum(axis=0)
        G_raw += blk.T @ blk
    c_mean = c_sum / max(1, n)
    u_raw = (c_mean / (np.linalg.norm(c_mean) + 1e-12)).astype(np.float32)

    cov64 = np.zeros((d, d), dtype=np.float64)
    for s in range(0, n, chunk):
        blk = np.asarray(C_tr[s : min(s + chunk, n)], dtype=np.float64) - c_mean[None, :]
        cov64 += blk.T @ blk
    cov64 /= max(1, n)
    cov64 = 0.5 * (cov64 + cov64.T)
    ev_c, evec_c = np.linalg.eigh(cov64)
    ev_c = np.clip(ev_c, 0.0, None)
    cov_half = ((evec_c * np.sqrt(np.clip(ev_c, 1e-8, None))) @ evec_c.T).astype(np.float32)

    G_raw /= max(1, n)
    G_raw = 0.5 * (G_raw + G_raw.T)
    ev_g, evec_g = np.linalg.eigh(G_raw)
    ev_g = np.clip(ev_g, 0.0, None)
    esqrt_g = np.sqrt(ev_g)
    scale_g = ev_g.sum() / max(esqrt_g.sum(), 1e-12)

    lam_opt = ev_g + 2.0 * scale_g * esqrt_g
    G_opt = (evec_g * lam_opt[None, :]) @ evec_g.T
    G_opt = (0.5 * (G_opt + G_opt.T)).astype(np.float32)
    G_opt_half = ((evec_g * np.sqrt(np.clip(lam_opt, 1e-8, None))) @ evec_g.T).astype(np.float32)

    return {
        "u_raw": u_raw,
        "ev_c": ev_c,
        "evec_c": evec_c,
        "cov_half": cov_half,
        "G_opt": G_opt,
        "G_opt_half": G_opt_half,
    }


def solve_ols_m(P: np.ndarray, W_c: np.ndarray, dev: torch.device, chunk_w: int = 4096) -> np.ndarray:
    """Closed-form ridge-stabilized OLS mixing matrix M (d, K) minimizing ||W_c - P_c M^T||_F^2."""
    Vw, K = P.shape
    d = W_c.shape[1]
    p_bar = P.mean(axis=0, dtype=np.float64).astype(np.float32)
    G = np.zeros((K, K), dtype=np.float64)
    B = np.zeros((K, d), dtype=np.float64)
    Wt = torch.from_numpy(W_c.astype(np.float32)).to(dev)
    with torch.no_grad():
        for s in range(0, Vw, chunk_w):
            e = min(s + chunk_w, Vw)
            Xt = torch.from_numpy(P[s:e].astype(np.float32) - p_bar[None, :]).to(dev)
            G += (Xt.T @ Xt).cpu().numpy().astype(np.float64)
            B += (Xt.T @ Wt[s:e]).cpu().numpy().astype(np.float64)
    G[np.diag_indices(K)] += 1e-2
    M = np.linalg.solve(G, B).astype(np.float32).T
    del Wt
    return M


def solve_m_variational_ard_f16(
    gamma_f16: torch.Tensor,
    W_c_t: torch.Tensor,
    ard_diag_pen: torch.Tensor | None = None,
    m_ridge: float = 1e-4,
    chunk_w: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact joint variational M-step with MacKay Empirical-Bayes ARD prior on atom columns."""
    V, K = gamma_f16.shape
    dev = W_c_t.device
    d = W_c_t.shape[1]

    g_sum = torch.zeros(K, dtype=torch.float64, device="cpu")
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        g_sum += gamma_f16[s:e].float().sum(dim=0, dtype=torch.float64)
    g_bar_dev = (g_sum / float(V)).float().to(dev)

    A = torch.zeros((K, K), dtype=torch.float32, device=dev)
    B = torch.zeros((d, K), dtype=torch.float32, device=dev)
    var_diag = torch.zeros(K, dtype=torch.float32, device=dev)

    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        g_b = gamma_f16[s:e].to(dev, dtype=torch.float32)
        gc_b = g_b - g_bar_dev[None, :]
        w_b = W_c_t[s:e]
        A.addmm_(gc_b.T, gc_b)
        B.addmm_(w_b.T, gc_b)
        var_diag += (g_b * (1.0 - g_b)).sum(dim=0)

    n_eff = A.diagonal().clone()
    idx = torch.arange(K, device=dev)
    base_ridge = float(m_ridge) * max(float(n_eff.mean().item()), 1.0)
    A[idx, idx] += var_diag + base_ridge
    if ard_diag_pen is not None:
        A[idx, idx] += ard_diag_pen.clamp(0.0, 1e6)

    A_cpu = A.cpu()
    B_cpu = B.cpu()
    del A, B
    _empty_cache(dev)
    try:
        M_T = torch.linalg.solve(A_cpu, B_cpu.T)
    except RuntimeError:
        A_cpu[torch.arange(K), torch.arange(K)] += 1e-2
        M_T = torch.linalg.solve(A_cpu, B_cpu.T)
    M = M_T.T.to(dev).contiguous()
    del A_cpu, B_cpu, M_T
    return M, g_bar_dev, n_eff


def init_kmeans_topm(
    Y: np.ndarray,
    K: int,
    dev: torch.device,
    top_m: int = 12,
    n_iters: int = 12,
    seed: int = 42,
) -> np.ndarray:
    """Spherical K-means seeding in whitened space, assigning each word its top-m nearest centroids."""
    Vw, d = Y.shape
    K = min(K, Vw)
    top_m = min(top_m, max(1, K - 1))
    rng = np.random.default_rng(seed)
    Yn = Y / (np.linalg.norm(Y, axis=1, keepdims=True) + 1e-12)
    w_norm = np.sum(Y * Y, axis=1)
    prob = w_norm / max(float(w_norm.sum()), 1e-12)
    idx = rng.choice(Vw, size=K, replace=False, p=prob)
    C_t = torch.from_numpy(Yn[idx].copy()).to(dev)
    Yt = torch.from_numpy(Yn).to(dev)
    assign = np.zeros(Vw, dtype=np.int32)
    with torch.no_grad():
        for _ in range(n_iters):
            for s in range(0, Vw, 8192):
                e = min(s + 8192, Vw)
                assign[s:e] = torch.argmax(Yt[s:e] @ C_t.T, dim=1).cpu().numpy()
            C_new = np.zeros((K, d), dtype=np.float32)
            cnt = np.bincount(assign, minlength=K)
            np.add.at(C_new, assign, Yn)
            dead = np.flatnonzero(cnt == 0)
            if len(dead) > 0:
                C_new[dead] = Yn[rng.choice(Vw, size=len(dead), replace=False, p=prob)]
            C_new /= np.linalg.norm(C_new, axis=1, keepdims=True) + 1e-12
            C_t = torch.from_numpy(C_new).to(dev)

    P_init = np.zeros((Vw, K), dtype=np.uint8)
    with torch.no_grad():
        for s in range(0, Vw, 8192):
            e = min(s + 8192, Vw)
            sim = (Yt[s:e] @ C_t.T).cpu().numpy()
            topm = np.argpartition(-sim, top_m, axis=1)[:, :top_m]
            rows = np.repeat(np.arange(s, e), top_m)
            P_init[rows, topm.ravel()] = 1
    return P_init


def cosgap_expand_whole(
    P_old: np.ndarray,
    Y_cov: np.ndarray,
    n_split: int,
    n_fresh: int,
    dev: torch.device,
    seed: int = 42,
) -> np.ndarray:
    """CosGap un-multiplexing expansion: bisect highest-dispersion atoms + add fresh norm-weighted seeds."""
    Vw, K_old = P_old.shape
    n_split = min(n_split, K_old)
    n_fresh = min(n_fresh, Vw)
    Yn = Y_cov / np.clip(np.linalg.norm(Y_cov, axis=1, keepdims=True), 1e-8, None)
    disp = np.zeros(K_old, dtype=np.float32)
    for k in range(K_old):
        idx = np.flatnonzero(P_old[:, k])
        if len(idx) < 4:
            continue
        sub = Yn[idx]
        mu = sub.mean(0)
        mu /= np.linalg.norm(mu) + 1e-12
        disp[k] = float(1.0 - (sub @ mu).mean()) * math.log1p(len(idx))

    split_atoms = np.argsort(-disp)[:n_split]
    P_new = np.zeros((Vw, K_old + n_split + n_fresh), dtype=np.uint8)
    P_new[:, :K_old] = P_old
    rng = np.random.default_rng(seed)
    for j, k in enumerate(split_atoms):
        idx = np.flatnonzero(P_old[:, k])
        if len(idx) < 4:
            continue
        sub_c = Yn[idx] - Yn[idx].mean(0, keepdims=True)
        v = rng.standard_normal(sub_c.shape[1]).astype(np.float32)
        for _ in range(6):
            v = sub_c.T @ (sub_c @ v)
            v /= np.linalg.norm(v) + 1e-12
        proj = sub_c @ v
        right = idx[proj >= 0]
        left = idx[proj < 0]
        if len(right) >= 2 and len(left) >= 2:
            P_new[right, k] = 0
            P_new[right, K_old + j] = 1

    norms2 = np.sum(Y_cov * Y_cov, axis=1)
    seed_ids = rng.choice(Vw, size=n_fresh, replace=False, p=norms2 / max(float(norms2.sum()), 1e-12))
    Cf = torch.from_numpy(Yn[seed_ids]).to(dev)
    Ynt = torch.from_numpy(Yn).to(dev)
    with torch.no_grad():
        for s in range(0, Vw, 8192):
            e = min(s + 8192, Vw)
            sim = Ynt[s:e] @ Cf.T
            top1 = torch.argmax(sim, dim=1).cpu().numpy()
            vals = sim[torch.arange(e - s, device=dev), torch.from_numpy(top1).to(dev)].cpu().numpy()
            good = np.flatnonzero(vals > 0.50)
            P_new[s + good, K_old + n_split + top1[good]] = 1
    return P_new


def run_tapered_eb_ard_f16(
    P_init_np: np.ndarray,
    W_c_t: torch.Tensor,
    gram_opt_t: torch.Tensor,
    ard_schedule: list[float],
    lambda_fixed: float = 0.145,
    T_start: float = 0.018,
    T_end: float = 0.0035,
    pi_0: float = 0.0008,
    inner_updates: int = 14,
    beta_prior_strength: float = 200.0,
    chunk_w: int = 4096,
    parents_np: np.ndarray | None = None,
    children_np: np.ndarray | None = None,
    J_tree: float = 0.0,
    tag: str = "TaperedARD",
) -> tuple[np.ndarray, dict]:
    """Tapered MacKay Empirical-Bayes ARD variational EM with optional Boltzmann TreeGated-DAG prior.

    When `parents_np`, `children_np`, and `J_tree > 0` are supplied, adds the exact mean-field
    energy E_tree(p) = J_tree * sum_{(a->u)} p_u (1 - p_a) encouraging hierarchical parent activation.
    """
    V, K = P_init_np.shape
    dev = W_c_t.device
    gamma_0 = min(float(pi_0), 1e-4)
    n_iters = len(ard_schedule)

    gamma_f16 = torch.empty((V, K), dtype=torch.float16)
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        p_b = torch.from_numpy(P_init_np[s:e])
        gamma_f16[s:e] = torch.where(
            p_b > 0, torch.tensor(0.95, dtype=torch.float16), torch.tensor(gamma_0, dtype=torch.float16)
        )

    M, g_bar, _ = solve_m_variational_ard_f16(gamma_f16, W_c_t, ard_diag_pen=None, chunk_w=chunk_w)
    with torch.no_grad():
        s0 = (M * (gram_opt_t @ M)).sum(dim=0).clamp_min(1e-8)
        s_med = float(torch.median(s0).item())

    has_edges = parents_np is not None and children_np is not None and len(parents_np) > 0 and J_tree > 0.0
    p_idx_t = torch.from_numpy(parents_np).to(dev) if has_edges else None
    c_idx_t = torch.from_numpy(children_np).to(dev) if has_edges else None

    neg_logit_pi0 = math.log((1.0 - pi_0) / pi_0)
    temps = np.geomspace(T_start, T_end, n_iters)
    pi_vec = torch.full((K,), pi_0, dtype=torch.float32, device=dev)
    dead_mask = torch.zeros(K, dtype=torch.bool, device=dev)
    history = []

    for it, (T, ard_m) in enumerate(zip(temps, ard_schedule), 1):
        with torch.no_grad():
            SM = gram_opt_t @ M
            G = M.T @ SM
            G = 0.5 * (G + G.T)
            diag_G = torch.diag(G).clone()
            h_shift = (M @ g_bar) @ SM

            pi_c = pi_vec.clamp(1e-5, 0.49)
            log_odds_k = torch.log(1.0 - pi_c) - torch.log(pi_c)
            lam_total_k = float(lambda_fixed) * (log_odds_k / neg_logit_pi0) + float(T) * log_odds_k
            lam_total_k = torch.where(dead_mask, torch.full_like(lam_total_k, 1e4), lam_total_k)
            inv_T = 1.0 / max(float(T), 1e-5)

            if has_edges and p_idx_t is not None and c_idx_t is not None:
                live_e = (~dead_mask[p_idx_t]) & (~dead_mask[c_idx_t])
                ep, ec = p_idx_t[live_e], c_idx_t[live_e]
            else:
                ep = ec = None

            col_sums = torch.zeros(K, dtype=torch.float32, device=dev)
            g_tot = 0.0
            for s in range(0, V, chunk_w):
                e = min(s + chunk_w, V)
                B_sz = e - s
                wb = W_c_t[s:e]
                gb = gamma_f16[s:e].to(dev, dtype=torch.float32)
                if dead_mask.any():
                    gb[:, dead_mask] = 0.0
                h_base = wb @ SM + h_shift[None, :]
                pG = gb @ G
                for _ in range(inner_updates):
                    a_ik = diag_G[None, :] - 2.0 * (h_base - pG + gb * diag_G[None, :])
                    if ep is not None and ep.numel() > 0:
                        tree_shift = torch.zeros((B_sz, K), dtype=torch.float32, device=dev)
                        tree_shift.index_add_(1, ec, float(J_tree) * (1.0 - gb[:, ep]))
                        tree_shift.index_add_(1, ep, -float(J_tree) * gb[:, ec])
                        a_ik = a_ik + tree_shift
                    logits = (-(a_ik + lam_total_k[None, :]) * inv_T).clamp(-20.0, 20.0)
                    g_target = torch.sigmoid(logits)
                    if dead_mask.any():
                        g_target[:, dead_mask] = 0.0
                    best_k = (g_target - gb).abs().argmax(dim=1)
                    row_idx = torch.arange(B_sz, device=dev)
                    old_v = gb[row_idx, best_k]
                    new_v = g_target[row_idx, best_k]
                    gb[row_idx, best_k] = new_v
                    pG = pG + (new_v - old_v)[:, None] * G[best_k]
                gamma_f16[s:e] = gb.to("cpu", dtype=torch.float16)
                col_sums += gb.sum(dim=0)
                g_tot += float(gb.sum().item())

            a0 = float(beta_prior_strength) * float(pi_0)
            b0 = float(beta_prior_strength) * (1.0 - float(pi_0))
            pi_vec = ((col_sums + a0) / (float(V) + a0 + b0)).clamp(1e-5, 0.49)

            c_ard_cur = float(ard_m) * s_med
            ard_pen = c_ard_cur / (diag_G.clamp_min(0.0) + 1e-4)
            ard_pen = torch.where(dead_mask, torch.full_like(ard_pen, 1e6), ard_pen)

            del G, SM
            _empty_cache(dev)

            M, g_bar, _ = solve_m_variational_ard_f16(gamma_f16, W_c_t, ard_diag_pen=ard_pen, chunk_w=chunk_w)
            s_cur = (M * (gram_opt_t @ M)).sum(dim=0)
            dead_mask = dead_mask | (s_cur < 1e-3) | (col_sums < 2.0)
            M[:, dead_mask] = 0.0
            n_alive = int((~dead_mask).sum().item())
            history.append({"iter": it, "T": round(float(T), 5), "ard": ard_m, "alive": n_alive, "bits": round(g_tot / V, 2)})
            print(f"    [{tag}] iter {it}/{n_iters} (T={T:.4f}, ard={ard_m:4.1f}): alive={n_alive:5d}/{K}, bits={g_tot/V:.2f}", flush=True)

    counts_bin = np.zeros(K, dtype=np.int64)
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        counts_bin += (gamma_f16[s:e].numpy() >= 0.5).sum(axis=0)
    keep = np.flatnonzero((counts_bin >= 1) & (~dead_mask.cpu().numpy()))
    if len(keep) == 0:
        keep = np.arange(min(K, 1))
    P_out = np.empty((V, len(keep)), dtype=np.uint8)
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        P_out[s:e] = (gamma_f16[s:e, keep].numpy() >= 0.5).astype(np.uint8)

    del gamma_f16, M
    gc.collect()
    _empty_cache(dev)
    return P_out, {"K_init": K, "K_eff": int(len(keep)), "history": history}


def ensure_min_one_bit(P_bin: np.ndarray, W_wc: np.ndarray, G_half: np.ndarray, dev: torch.device) -> np.ndarray:
    """Assign any zero-bit row its highest-cosine atom centroid so every word has >= 1 active bit."""
    zb = np.flatnonzero(P_bin.sum(axis=1) == 0)
    if len(zb) == 0:
        return P_bin
    Y_init = W_wc @ G_half
    with torch.no_grad():
        Gt = torch.from_numpy(P_bin.astype(np.float32)).to(dev)
        Yt = torch.from_numpy(Y_init.astype(np.float32)).to(dev)
        cents = F.normalize((Gt.T @ Yt) / (Gt.sum(dim=0, keepdim=True).T + 1e-6), dim=1)
        best_c = torch.argmax(F.normalize(Yt[zb], dim=1) @ cents.T, dim=1).cpu().numpy()
    P_bin = P_bin.copy()
    P_bin[zb, best_c] = 1
    return P_bin


def discover_parent_child_dag(
    P_np: np.ndarray,
    min_count: int = 8,
    p_cond_thresh: float = 0.65,
    size_ratio: float = 2.2,
    dev: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Discover unsupervised parent->child edges (a->u) where P(a=1|u=1) >= p_cond_thresh and |a| >= size_ratio*|u|."""
    V, K = P_np.shape
    counts = P_np.sum(axis=0).astype(np.float64)
    dev = _resolve_device(dev)
    C_kk = np.zeros((K, K), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, V, 4096):
            e = min(s + 4096, V)
            Pb = torch.from_numpy(P_np[s:e].astype(np.float32)).to(dev)
            C_kk += (Pb.T @ Pb).cpu().numpy()
            del Pb
    _empty_cache(dev)

    parents, children, cond_probs = [], [], []
    for u in range(K):
        cu = counts[u]
        if cu < min_count or cu > 0.25 * V:
            continue
        cond = C_kk[:, u] / max(cu, 1.0)
        valid_a = np.flatnonzero((counts >= size_ratio * cu) & (cond >= p_cond_thresh))
        if len(valid_a) == 0:
            continue
        best_score = cond[valid_a] - 1e-4 * np.log(counts[valid_a] + 1.0)
        a = int(valid_a[int(np.argmax(best_score))])
        parents.append(a)
        children.append(u)
        cond_probs.append(float(cond[a]))

    return (
        np.array(parents, dtype=np.int64),
        np.array(children, dtype=np.int64),
        {
            "n_edges": len(parents),
            "unique_parents": len(set(parents)),
            "mean_p_parent_given_child": round(float(np.mean(cond_probs)) if cond_probs else 0.0, 4),
        },
    )


def run_peeled_em_with_metric(
    P_init_np: np.ndarray,
    W_c_np: np.ndarray,
    gram_t: torch.Tensor,
    u_bias_np: np.ndarray,
    ard_schedule: list[float],
    lambda_mult_smed: float,
    T_mult_smed: tuple[float, float],
    pi_0: float = 0.0008,
    inner_updates: int = 16,
    chunk_w: int = 4096,
    tag: str = "PeeledEM",
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Bias-peeled variational EM under PSD metric `gram_t`, peeling out the 1D mean-context axis `u_bias_np`."""
    V, K = P_init_np.shape
    dev = gram_t.device
    W_c_t = torch.from_numpy(W_c_np.astype(np.float32)).to(dev)
    u_t = torch.from_numpy((u_bias_np / (np.linalg.norm(u_bias_np) + 1e-12)).astype(np.float32)).to(dev)
    Gu = gram_t @ u_t
    uGu = float((u_t @ Gu).item())

    b_t = (W_c_t @ Gu) / max(uGu, 1e-8)
    b_t = b_t - b_t.mean()
    W_sem_t = W_c_t - b_t[:, None] * u_t[None, :]

    gamma_0 = min(float(pi_0), 1e-4)
    gamma_f16 = torch.empty((V, K), dtype=torch.float16)
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        p_b = torch.from_numpy(P_init_np[s:e])
        gamma_f16[s:e] = torch.where(
            p_b > 0, torch.tensor(0.95, dtype=torch.float16), torch.tensor(gamma_0, dtype=torch.float16)
        )

    M, g_bar, _ = solve_m_variational_ard_f16(gamma_f16, W_sem_t, ard_diag_pen=None, chunk_w=chunk_w)
    with torch.no_grad():
        s0 = (M * (gram_t @ M)).sum(dim=0).clamp_min(1e-8)
        s_med = float(torch.median(s0).item())

    lambda_fixed = float(lambda_mult_smed) * s_med
    T_start = float(T_mult_smed[0]) * s_med
    T_end = float(T_mult_smed[1]) * s_med
    neg_logit_pi0 = math.log((1.0 - pi_0) / pi_0)
    temps = np.geomspace(T_start, T_end, len(ard_schedule))
    pi_vec = torch.full((K,), pi_0, dtype=torch.float32, device=dev)
    dead_mask = torch.zeros(K, dtype=torch.bool, device=dev)

    for it, (T, ard_m) in enumerate(zip(temps, ard_schedule), 1):
        with torch.no_grad():
            mGu = M.T @ Gu
            shift_u = float((g_bar @ mGu).item())
            pred_u = torch.empty(V, dtype=torch.float32, device=dev)
            for s in range(0, V, chunk_w):
                e = min(s + chunk_w, V)
                pred_u[s:e] = gamma_f16[s:e].to(dev, dtype=torch.float32) @ mGu - shift_u
            b_t = ((W_c_t @ Gu) - pred_u) / max(uGu, 1e-8)
            b_t = b_t - b_t.mean()
            W_sem_t = W_c_t - b_t[:, None] * u_t[None, :]

            SM = gram_t @ M
            G = 0.5 * (M.T @ SM + (M.T @ SM).T)
            diag_G = torch.diag(G).clone()
            h_shift = (M @ g_bar) @ SM

            pi_c = pi_vec.clamp(1e-5, 0.49)
            log_odds_k = torch.log(1.0 - pi_c) - torch.log(pi_c)
            lam_total_k = float(lambda_fixed) * (log_odds_k / neg_logit_pi0) + float(T) * log_odds_k
            lam_total_k = torch.where(dead_mask, torch.full_like(lam_total_k, 1e4), lam_total_k)
            inv_T = 1.0 / max(float(T), 1e-6)

            col_sums = torch.zeros(K, dtype=torch.float32, device=dev)
            g_tot = 0.0
            for s in range(0, V, chunk_w):
                e = min(s + chunk_w, V)
                B_sz = e - s
                wb = W_sem_t[s:e]
                gb = gamma_f16[s:e].to(dev, dtype=torch.float32)
                if dead_mask.any():
                    gb[:, dead_mask] = 0.0
                h_base = wb @ SM + h_shift[None, :]
                pG = gb @ G
                for _ in range(inner_updates):
                    a_ik = diag_G[None, :] - 2.0 * (h_base - pG + gb * diag_G[None, :])
                    g_target = torch.sigmoid((-(a_ik + lam_total_k[None, :]) * inv_T).clamp(-20.0, 20.0))
                    if dead_mask.any():
                        g_target[:, dead_mask] = 0.0
                    best_k = (g_target - gb).abs().argmax(dim=1)
                    row_idx = torch.arange(B_sz, device=dev)
                    old_v = gb[row_idx, best_k]
                    new_v = g_target[row_idx, best_k]
                    gb[row_idx, best_k] = new_v
                    pG = pG + (new_v - old_v)[:, None] * G[best_k]
                gamma_f16[s:e] = gb.to("cpu", dtype=torch.float16)
                col_sums += gb.sum(dim=0)
                g_tot += float(gb.sum().item())

            a0 = 200.0 * float(pi_0)
            b0 = 200.0 * (1.0 - float(pi_0))
            pi_vec = ((col_sums + a0) / (float(V) + a0 + b0)).clamp(1e-5, 0.49)
            ard_pen = (float(ard_m) * s_med) / (diag_G.clamp_min(0.0) + 1e-5)
            ard_pen = torch.where(dead_mask, torch.full_like(ard_pen, 1e6), ard_pen)
            del G, SM
            _empty_cache(dev)

            M, g_bar, _ = solve_m_variational_ard_f16(gamma_f16, W_sem_t, ard_diag_pen=ard_pen, chunk_w=chunk_w)
            s_cur = (M * (gram_t @ M)).sum(dim=0)
            dead_mask = dead_mask | (s_cur < 1e-4 * s_med) | (col_sums < 2.0)
            M[:, dead_mask] = 0.0
            print(f"    [{tag}] iter {it}/{len(ard_schedule)}: alive={int((~dead_mask).sum()):5d}/{K}, bits={g_tot/V:.2f}", flush=True)

    counts_bin = np.zeros(K, dtype=np.int64)
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        counts_bin += (gamma_f16[s:e].numpy() >= 0.5).sum(axis=0)
    keep = np.flatnonzero((counts_bin >= 1) & (~dead_mask.cpu().numpy()))
    if len(keep) == 0:
        keep = np.arange(min(K, 1))
    P_out = np.empty((V, len(keep)), dtype=np.uint8)
    for s in range(0, V, chunk_w):
        e = min(s + chunk_w, V)
        P_out[s:e] = (gamma_f16[s:e, keep].numpy() >= 0.5).astype(np.uint8)

    zb = np.flatnonzero(P_out.sum(1) == 0)
    if len(zb) > 0:
        with torch.no_grad():
            best_c = torch.argmax(W_sem_t[torch.from_numpy(zb).to(dev)] @ (gram_t @ M[:, keep]), dim=1).cpu().numpy()
        P_out[zb, best_c] = 1

    M_cf = solve_ols_m(P_out, W_c_np, dev, chunk_w=chunk_w)
    del gamma_f16, M, W_c_t, W_sem_t, b_t
    gc.collect()
    _empty_cache(dev)
    return P_out, M_cf, {"K_eff": int(len(keep)), "avg_bits": round(float(P_out.sum() / V), 3), "s_med": round(s_med, 4)}


def refine_mixing_matrix_stage2(
    W_full: np.ndarray,
    whole_word_indices: np.ndarray,
    P_bin: np.ndarray,
    M_init: np.ndarray,
    C_train: np.ndarray,
    C_val: np.ndarray,
    cov_half: np.ndarray | None = None,
    n_steps: int = 1200,
    lr_base: float = 8.0e-5,
    mu_coh: float = 2e-3,
    batch_c: int = 128,
    seed: int = 42,
    device: str | torch.device | None = None,
    tag: str = "KL-FT",
) -> tuple[np.ndarray, float]:
    """Exact analytical Hybrid KL fine-tuning of M with frozen binary P + optional Sigma_C coherence penalty.

    Replaces the `whole_word_indices` rows of `W_full` by `P_c @ M^T + w_bar` while keeping all
    remaining rows fixed, minimizing teacher KL on `C_train` with validation selection on `C_val`.
    """
    dev = _resolve_device(device)
    V, d = W_full.shape
    Vw, K = P_bin.shape
    W_whole_raw = W_full[whole_word_indices]
    w_mean_whole = W_whole_raw.mean(axis=0, keepdims=True)
    p_bar = P_bin.mean(axis=0, dtype=np.float64).astype(np.float32)

    quar_mask = np.ones(V, dtype=bool)
    quar_mask[whole_word_indices] = False
    quar_idx = np.flatnonzero(quar_mask)

    W_full_t = torch.from_numpy(W_full.astype(np.float32)).to(dev)
    w_mean_t = torch.from_numpy(w_mean_whole.astype(np.float32)).to(dev)
    P_wc_f16 = torch.from_numpy((P_bin.astype(np.float32) - p_bar[None, :]).astype(np.float16)).to(dev)
    whole_idx_t = torch.from_numpy(whole_word_indices.astype(np.int64)).to(dev)
    quar_idx_t = torch.from_numpy(quar_idx.astype(np.int64)).to(dev)
    C_tr_t = torch.from_numpy(C_train.astype(np.float32)).to(dev)
    C_val_t = torch.from_numpy(C_val.astype(np.float32)).to(dev)
    cov_half_t = torch.from_numpy(cov_half.astype(np.float32)).to(dev) if (mu_coh > 0.0 and cov_half is not None) else None

    lr_M = lr_base / max(float(K) / float(d), 1.0)
    M_anchor = torch.from_numpy(M_init.astype(np.float32).copy()).to(dev)
    M_param = torch.nn.Parameter(torch.from_numpy(M_init.astype(np.float32).copy()).to(dev))
    opt = torch.optim.Adam([M_param], lr=lr_M)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_steps), eta_min=0.05 * lr_M)
    rng = np.random.default_rng(seed)

    n_tr = len(C_train)
    eff_batch = min(batch_c, n_tr)
    anchor_reg = 1e-3 / float(d * K)
    coh_scale = float(mu_coh) / float(max(K, 1))
    best_val = float("inf")
    best_M = M_init.astype(np.float32).copy()
    eval_every = max(1, min(400, n_steps))

    def _eval_val_kl() -> float:
        with torch.no_grad():
            W_hat_w = torch.empty((Vw, d), dtype=torch.float32, device=dev)
            for s in range(0, Vw, 8192):
                e = min(s + 8192, Vw)
                W_hat_w[s:e] = P_wc_f16[s:e].float() @ M_param.detach().T + w_mean_t
            W_hyb = W_full_t.clone()
            W_hyb[whole_idx_t] = W_hat_w
            kls = []
            for s in range(0, len(C_val_t), 64):
                cb = C_val_t[s : s + 64]
                lpt = F.log_softmax(cb @ W_full_t.T, dim=-1)
                lph = F.log_softmax(cb @ W_hyb.T, dim=-1)
                kls.append((lpt.exp() * (lpt - lph)).sum(dim=-1).cpu().numpy())
            return float(np.concatenate(kls).mean())

    for step in range(1, n_steps + 1):
        c_ids = rng.choice(n_tr, size=eff_batch, replace=False)
        cb = C_tr_t[c_ids]
        with torch.no_grad():
            lt = cb @ W_full_t.T
            p_t = torch.softmax(lt, dim=-1)
            lse_quar = torch.logsumexp(lt[:, quar_idx_t], dim=-1, keepdim=True) if len(quar_idx) > 0 else None
            p_whole_t = p_t[:, whole_idx_t]

            cb_M = cb @ M_param.detach()
            bias_b = cb @ w_mean_t.T
            lg_w = torch.empty((eff_batch, Vw), dtype=torch.float32, device=dev)
            for s in range(0, Vw, 16384):
                e = min(s + 16384, Vw)
                lg_w[:, s:e] = cb_M @ P_wc_f16[s:e].float().T + bias_b

            lse_w = torch.logsumexp(lg_w, dim=-1, keepdim=True)
            lse_all = torch.logaddexp(lse_w, lse_quar) if lse_quar is not None else lse_w
            p_h_w = torch.exp(lg_w - lse_all)
            diff_w = (p_h_w - p_whole_t) / float(eff_batch)

            d_cbM = torch.zeros((eff_batch, K), dtype=torch.float32, device=dev)
            for s in range(0, Vw, 16384):
                e = min(s + 16384, Vw)
                d_cbM += diff_w[:, s:e] @ P_wc_f16[s:e].float()
            grad_M = cb.T @ d_cbM + anchor_reg * (M_param.detach() - M_anchor)

            if cov_half_t is not None and mu_coh > 0.0:
                Mcov = cov_half_t @ M_param.detach()
                S_dd = Mcov @ Mcov.T
                diag_n2 = (Mcov * Mcov).sum(dim=0)
                grad_Mcov = (2.0 * coh_scale) * (S_dd @ Mcov - Mcov * diag_n2[None, :])
                grad_M = grad_M + (cov_half_t @ grad_Mcov)

        opt.zero_grad()
        M_param.grad = grad_M
        torch.nn.utils.clip_grad_norm_([M_param], 5.0)
        opt.step()
        sched.step()

        if step % eval_every == 0 or step == n_steps:
            vkl = _eval_val_kl()
            if vkl < best_val:
                best_val = vkl
                best_M = M_param.detach().cpu().numpy().copy()
            print(f"    [{tag} step {step:4d}/{n_steps}] val_kl={vkl:.4f} (best={best_val:.4f})", flush=True)

    del W_full_t, P_wc_f16, C_tr_t, C_val_t, M_anchor, M_param
    _empty_cache(dev)
    return best_M.astype(np.float32), best_val


def prune_low_variance_blobs(
    P_bin: np.ndarray,
    M_ft: np.ndarray,
    cov_half: np.ndarray,
    size_thresh: int = 100,
    var_ratio_thresh: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Drop broad columns (n_k >= size_thresh) carrying negligible Sigma_C variance (< var_ratio_thresh * median)."""
    Mc = cov_half @ M_ft
    v_k = (Mc * Mc).sum(axis=0)
    n_k = P_bin.sum(axis=0)
    active = n_k >= 1
    med_v = float(np.median(v_k[active])) if active.any() else 0.0
    kill = (n_k >= size_thresh) & (v_k < var_ratio_thresh * med_v)
    keep_mask = ~kill

    P_new = P_bin[:, keep_mask].copy()
    zb = np.flatnonzero(P_new.sum(axis=1) == 0)
    if len(zb) > 0:
        killed_ids = np.flatnonzero(kill)
        for r in zb:
            act_k = killed_ids[P_bin[r, killed_ids] > 0]
            if len(act_k) > 0:
                keep_mask[int(act_k[int(np.argmax(v_k[act_k]))])] = True
        P_new = P_bin[:, keep_mask].copy()

    return P_new, M_ft[:, keep_mask].copy(), int((~keep_mask).sum())


def recover_codebook_stage1(
    W_whole: np.ndarray,
    C_train: np.ndarray,
    cfg: RecoveryConfig = RecoveryConfig(),
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Execute Stages 0–3 (EM + CosGap + TreeGated-DAG + Bias-Peeled LightTemp Cov(C) EM) to recover binary P."""
    dev = _resolve_device(device)
    W_wc = (W_whole.astype(np.float32) - W_whole.astype(np.float32).mean(axis=0, keepdims=True)).astype(np.float32)
    metrics = compute_context_metrics(C_train)
    cov_half = metrics["cov_half"]
    G_opt_half = metrics["G_opt_half"]
    gram_opt_t = torch.from_numpy(metrics["G_opt"]).to(dev)
    W_wc_t = torch.from_numpy(W_wc).to(dev)

    Y_cov = W_wc @ cov_half
    Y_gopt = W_wc @ G_opt_half

    # Stage 0: K=4d spherical k-means seed -> CosGap expand to 6d -> 8d -> MildARD EM
    print("=== Stage 0: K-means Seed + CosGap Expansion + Tapered EB-ARD ===", flush=True)
    P_4d_init = init_kmeans_topm(Y_gopt, cfg.k_seed, dev, top_m=cfg.kmeans_top_m, n_iters=cfg.kmeans_iters, seed=cfg.seed)
    P_4d, _ = run_tapered_eb_ard_f16(
        P_4d_init, W_wc_t, gram_opt_t,
        ard_schedule=[0.0] * cfg.seed_em_iters, lambda_fixed=cfg.seed_lambda,
        pi_0=max(14.0 / float(P_4d_init.shape[1]), 0.0008), inner_updates=cfg.stage0_inner, chunk_w=cfg.chunk_w, tag="Stage0-Seed",
    )
    P_4d = ensure_min_one_bit(P_4d, W_wc, G_opt_half, dev)
    P_6d_init = cosgap_expand_whole(P_4d, Y_cov, cfg.cosgap_n_split, cfg.cosgap_n_fresh, dev, seed=cfg.seed)
    P_8d_init = cosgap_expand_whole(P_6d_init, Y_cov, cfg.cosgap_n_split, cfg.cosgap_n_fresh, dev, seed=cfg.seed)
    del P_4d_init, P_4d, P_6d_init
    gc.collect()

    P_8d, _ = run_tapered_eb_ard_f16(
        P_8d_init, W_wc_t, gram_opt_t,
        ard_schedule=cfg.stage0_ard, lambda_fixed=cfg.stage0_lambda,
        pi_0=max(14.0 / float(P_8d_init.shape[1]), 0.0008), inner_updates=cfg.stage0_inner, chunk_w=cfg.chunk_w, tag="Stage0-MildARD",
    )
    P_8d = ensure_min_one_bit(P_8d, W_wc, G_opt_half, dev)
    del P_8d_init

    # Stage 1: Re-expand to k_target_expand + Calib13b EM
    print("=== Stage 1: Calibrated CosGap Re-Expansion ===", flush=True)
    n_add = max(0, cfg.k_target_expand - P_8d.shape[1])
    P_s1_init = cosgap_expand_whole(P_8d, Y_cov, n_add // 2, n_add - n_add // 2, dev, seed=cfg.seed) if n_add > 0 else P_8d
    P_c13, _ = run_tapered_eb_ard_f16(
        P_s1_init, W_wc_t, gram_opt_t,
        ard_schedule=cfg.stage1_ard, lambda_fixed=cfg.stage1_lambda,
        pi_0=max(14.0 / float(P_s1_init.shape[1]), 0.0008), inner_updates=cfg.stage1_inner, chunk_w=cfg.chunk_w, tag="Stage1-Calib",
    )
    P_c13 = ensure_min_one_bit(P_c13, W_wc, G_opt_half, dev)
    del P_8d, P_s1_init

    # Stage 2: Unsupervised DAG discovery + Boltzmann TreeGated-DAG EB-ARD
    print("=== Stage 2: Unsupervised Parent-Child DAG + Boltzmann TreeGated-DAG EM ===", flush=True)
    parents_dag, children_dag, dag_stats = discover_parent_child_dag(
        P_c13, min_count=cfg.dag_min_count, p_cond_thresh=cfg.dag_p_cond_thresh, size_ratio=cfg.dag_size_ratio, dev=dev
    )
    print(f"    [DAG] {dag_stats}", flush=True)
    P_tg, _ = run_tapered_eb_ard_f16(
        P_c13, W_wc_t, gram_opt_t,
        ard_schedule=cfg.stage2_ard, lambda_fixed=cfg.stage2_lambda,
        T_start=cfg.stage2_t_start, T_end=cfg.stage2_t_end,
        pi_0=max(13.5 / float(P_c13.shape[1]), 0.0008), inner_updates=cfg.stage2_inner, chunk_w=cfg.chunk_w,
        parents_np=parents_dag, children_np=children_dag, J_tree=cfg.stage2_j_tree, tag="Stage2-TreeGated",
    )
    zb = np.flatnonzero(P_tg.sum(axis=1) == 0)
    if len(zb) > 0:
        P_tg[zb, 0] = 1
    del P_c13

    # Stage 3A: Bias-peeled lightly-tempered Cov(C) EM (alpha_sqrt = 0.35)
    print("=== Stage 3A: Bias-Peeled Lightly-Tempered Cov(C) EM ===", flush=True)
    M_tmp = torch.from_numpy(solve_ols_m(P_tg, W_wc, dev, chunk_w=cfg.chunk_w)).to(dev)
    s_med_20 = float(torch.median((M_tmp * (gram_opt_t @ M_tmp)).sum(0).clamp_min(1e-8)).item())
    lam_ratio = 0.205 / max(s_med_20, 1e-8)
    t_ratios = (0.014 / max(s_med_20, 1e-8), 0.0030 / max(s_med_20, 1e-8))
    del M_tmp, gram_opt_t, W_wc_t
    _empty_cache(dev)

    ev_c, evec_c = metrics["ev_c"], metrics["evec_c"]
    esqrt_c = np.sqrt(ev_c)
    scale_c = ev_c.sum() / max(esqrt_c.sum(), 1e-12)
    ridge_c = 1e-4 * float(ev_c.mean())
    lam_a = ev_c + float(cfg.alpha_sqrt) * scale_c * esqrt_c + ridge_c
    G_a = (evec_c * lam_a[None, :]) @ evec_c.T
    G_a_t = torch.from_numpy((0.5 * (G_a + G_a.T)).astype(np.float32)).to(dev)

    P_run, M_ols, em_info = run_peeled_em_with_metric(
        P_tg, W_wc, G_a_t, metrics["u_raw"],
        ard_schedule=cfg.stage3_ard, lambda_mult_smed=lam_ratio, T_mult_smed=t_ratios,
        pi_0=cfg.stage3_pi0, inner_updates=cfg.stage3_inner, chunk_w=cfg.chunk_w, tag="Stage3-PeeledEM",
    )
    del G_a_t, P_tg
    _empty_cache(dev)
    return P_run, M_ols, {"dag_stats": dag_stats, "em_info": em_info, "cov_half": cov_half}


def recover_codebook_full(
    W_full: np.ndarray,
    C_contexts: np.ndarray,
    whole_word_indices: np.ndarray,
    cfg: RecoveryConfig = RecoveryConfig(),
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Run the complete end-to-end LCM recovery pipeline (Stages 0 -> 4) from raw W and C.

    Args:
        W_full: (V, d) frozen output unembedding matrix of a pretrained LLM.
        C_contexts: (N, d) final-layer pre-unembedding context activations from unlabeled text.
        whole_word_indices: (V_w,) integer token IDs for standalone whole words.
        cfg: RecoveryConfig with exact default hyperparameters for Qwen3-4B-Base.
        device: 'cuda', 'mps', 'cpu', or None (auto-select).
    Returns:
        P_final: (V_w, K) uint8 binary codebook in {0, 1}.
        M_final: (d, K) float32 mixing matrix.
        summary: dictionary of stage stats and validation KL.
    """
    t0 = time.time()
    dev = _resolve_device(device)
    N = len(C_contexts)
    if N > cfg.n_holdout_tail:
        C_tr = C_contexts[: -cfg.n_holdout_tail]
        C_val = C_contexts[-(cfg.n_val + cfg.n_test) : -cfg.n_test]
    else:
        n_v = max(1, min(cfg.n_val, N // 5))
        C_tr = C_contexts[:-n_v]
        C_val = C_contexts[-n_v:]

    P_s3, M_ols, s1_meta = recover_codebook_stage1(W_full[whole_word_indices], C_tr, cfg=cfg, device=dev)
    cov_half = s1_meta["cov_half"]

    print("=== Stage 3B: Two-Phase Analytical Hybrid KL Fine-Tuning ===", flush=True)
    M_ft1, vkl1 = refine_mixing_matrix_stage2(
        W_full, whole_word_indices, P_s3, M_ols, C_tr, C_val, cov_half=None,
        n_steps=cfg.stage3_kl_steps_phase1, lr_base=cfg.stage3_kl_lr_phase1, mu_coh=0.0,
        batch_c=cfg.batch_c, seed=cfg.seed, device=dev, tag="Stage3-KL-P1",
    )
    M_ft2, vkl2 = refine_mixing_matrix_stage2(
        W_full, whole_word_indices, P_s3, M_ft1, C_tr, C_val, cov_half=cov_half,
        n_steps=cfg.stage3_kl_steps_phase2, lr_base=cfg.stage3_kl_lr_phase2, mu_coh=cfg.coherence_weight,
        batch_c=cfg.batch_c, seed=cfg.seed, device=dev, tag="Stage3-KL-P2",
    )

    print("=== Stage 4: Post-KL Low-Variance Broad-Atom Pruning & Final Polish ===", flush=True)
    P_final, M_pruned, n_pruned = prune_low_variance_blobs(
        P_s3, M_ft2, cov_half, size_thresh=cfg.prune_size_thresh, var_ratio_thresh=cfg.prune_var_ratio_thresh
    )
    print(f"    Pruned {n_pruned} low-variance broad columns -> K={P_final.shape[1]}, avg_bits={P_final.sum()/len(whole_word_indices):.3f}", flush=True)
    M_final, vkl_final = refine_mixing_matrix_stage2(
        W_full, whole_word_indices, P_final, M_pruned, C_tr, C_val, cov_half=cov_half,
        n_steps=cfg.stage4_kl_steps, lr_base=cfg.stage4_kl_lr, mu_coh=cfg.coherence_weight,
        batch_c=cfg.batch_c, seed=cfg.seed, device=dev, tag="Stage4-Polish",
    )

    summary = {
        "K_final": int(P_final.shape[1]),
        "V_whole": int(P_final.shape[0]),
        "avg_bits": round(float(P_final.sum() / P_final.shape[0]), 3),
        "zero_bit_words": int((P_final.sum(axis=1) == 0).sum()),
        "pruned_low_var_blobs": n_pruned,
        "val_kl_stage3_p1": round(vkl1, 4),
        "val_kl_stage3_p2": round(vkl2, 4),
        "val_kl_final": round(vkl_final, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    return P_final, M_final, summary


def save_sparse_codebook(path: str | Path, P_bin: np.ndarray) -> None:
    """Save binary (V_w, K) matrix in the exact compressed (rows, cols, shape) format of the Hugging Face release."""
    rows, cols = np.nonzero(P_bin)
    np.savez_compressed(
        path,
        rows=rows.astype(np.int32),
        cols=cols.astype(np.int32),
        shape=np.array(P_bin.shape, dtype=np.int64),
    )
