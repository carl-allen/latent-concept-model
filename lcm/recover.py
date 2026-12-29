"""Reference implementation of Algorithm 1: Unsupervised Recovery of Binary Codebook P and Mixing Matrix M."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class RecoveryConfig:
    """Hyperparameters matching Algorithm 1 in Part I & the ICML companion paper."""

    k_init: int = 16280
    alpha_whiten: float = 0.35
    ridge_scale: float = 1e-4
    sparsity_scale: float = 0.25
    coherence_weight: float = 2e-3
    parent_threshold: float = 0.85
    stage1_outer_steps: int = 20
    stage2_steps: int = 4800
    stage2_lr: float = 8e-5
    stage2_batch_size: int = 256


def compute_whitened_embeddings(
    W_whole: np.ndarray,
    C_contexts: np.ndarray,
    alpha: float = 0.35,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Step 1 of Algorithm 1: project out mean context direction c_bar, centre, and whiten by Sigma_C^{alpha/2}.

    Args:
        W_whole: (V_w, d) whole-word rows of frozen unembedding matrix W.
        C_contexts: (N, d) final-layer pre-unembedding context vectors from unlabeled text.
        alpha: whitening exponent (default 0.35).
    Returns:
        Y: (V_w, d) whitened embeddings.
        W_cent: (V_w, d) c_bar-projected, vocabulary-centred embeddings.
        sigma_half: (d, d) Sigma_C^{alpha/2}.
        sigma_inv_half: (d, d) Sigma_C^{-alpha/2}.
    """
    c_bar = C_contexts.mean(axis=0, dtype=np.float64)
    u_hat = c_bar / (np.linalg.norm(c_bar) + 1e-12)

    Cc = C_contexts.astype(np.float64) - c_bar[None, :]
    cov = (Cc.T @ Cc) / max(1, len(Cc) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    sigma_half = ((eigvecs * (eigvals ** (0.5 * alpha))) @ eigvecs.T).astype(np.float32)
    sigma_inv_half = ((eigvecs * (eigvals ** (-0.5 * alpha))) @ eigvecs.T).astype(np.float32)

    W64 = W_whole.astype(np.float64)
    W_perp = W64 - np.outer(W64 @ u_hat, u_hat)
    W_cent = (W_perp - W_perp.mean(axis=0, keepdims=True)).astype(np.float32)
    Y = W_cent @ sigma_half
    return Y, W_cent, sigma_half, sigma_inv_half


def infer_parent_edges(P_bin: np.ndarray, tau: float = 0.85) -> list[tuple[int, int]]:
    """Infer unsupervised taxonomic parent edges (u -> a) where P(a=1 | u=1) >= tau and |a| >= 2|u|."""
    counts = P_bin.sum(axis=0)
    co = P_bin.T @ P_bin
    edges: list[tuple[int, int]] = []
    k = P_bin.shape[1]
    for u in range(k):
        cu = counts[u]
        if cu < 2:
            continue
        cond = co[u] / max(1.0, float(cu))
        parents = np.flatnonzero((cond >= tau) & (counts >= 2 * cu))
        for a in parents:
            if a != u:
                edges.append((int(u), int(a)))
    return edges


def recover_codebook_stage1(
    W_whole: np.ndarray,
    C_contexts: np.ndarray,
    cfg: RecoveryConfig = RecoveryConfig(),
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Stage 1 of Algorithm 1: Sigma_C-weighted alternating minimization for binary P and mixing matrix M.

    Returns:
        P_bin: (V_w, K) binary matrix in {0, 1}.
        M: (d, K) mixing matrix.
    """
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")))
    Y_np, _, sigma_half_np, sigma_inv_half_np = compute_whitened_embeddings(
        W_whole, C_contexts, alpha=cfg.alpha_whiten
    )
    V_w, d = Y_np.shape
    K = min(cfg.k_init, V_w)

    Y = torch.from_numpy(Y_np).to(dev)
    # Seed P via normalized top-k cosine neighborhoods in whitened space
    Y_unit = F.normalize(Y, dim=1)
    seed_idx = torch.randperm(V_w, device=dev)[:K]
    D = Y_unit[seed_idx].T.clone()  # (d, K)
    P = torch.zeros((V_w, K), dtype=torch.float32, device=dev)

    lam_m = cfg.ridge_scale * float(np.trace(sigma_half_np @ sigma_half_np) / d)
    eye_k = torch.eye(K, device=dev)

    for _ in range(cfg.stage1_outer_steps):
        # Greedy parallel binary coordinate update on P (1-pass residual matching per step)
        P_c = P - P.mean(dim=0, keepdim=True)
        R = Y - P_c @ D.T
        col_norms2 = (D * D).sum(dim=0).clamp_min(1e-6)  # (K,)
        lam_sp = cfg.sparsity_scale * float(col_norms2.median().item())

        scores = R @ D  # (V_w, K)
        delta_on = -2.0 * scores + col_norms2[None, :] + lam_sp
        delta_off = 2.0 * scores + col_norms2[None, :] - lam_sp
        flip_on = (P == 0) & (delta_on < 0)
        flip_off = (P == 1) & (delta_off < 0)
        # Flip at most 1 best bit per word per sub-step for stability
        best_gain_on, idx_on = (delta_on.masked_fill(~flip_on, 0.0)).min(dim=1)
        best_gain_off, idx_off = (delta_off.masked_fill(~flip_off, 0.0)).min(dim=1)
        row_ar = torch.arange(V_w, device=dev)
        do_on = best_gain_on < best_gain_off
        P[row_ar[do_on & (best_gain_on < 0)], idx_on[do_on & (best_gain_on < 0)]] = 1.0
        P[row_ar[(~do_on) & (best_gain_off < 0)], idx_off[(~do_on) & (best_gain_off < 0)]] = 0.0

        # Closed-form ridge update on whitened dictionary D = Sigma_C^{alpha/2} M
        P_c = P - P.mean(dim=0, keepdim=True)
        D = torch.linalg.solve(P_c.T @ P_c + lam_m * eye_k, P_c.T @ Y).T

    # Un-whiten M = Sigma_C^{-alpha/2} D and drop dead columns
    P_np = (P.cpu().numpy() > 0.5).astype(np.int8)
    M_np = sigma_inv_half_np @ D.cpu().numpy()
    alive = P_np.sum(axis=0) > 0
    return P_np[:, alive], M_np[:, alive].astype(np.float32)


def refine_mixing_matrix_stage2(
    W_full: np.ndarray,
    whole_word_indices: np.ndarray,
    P_bin: np.ndarray,
    M_init: np.ndarray,
    C_train: np.ndarray,
    C_val: np.ndarray,
    cfg: RecoveryConfig = RecoveryConfig(),
    device: str | torch.device | None = None,
) -> np.ndarray:
    """Stage 2 of Algorithm 1: freeze binary P and refine M against held-out next-word KL divergence."""
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")))
    W_t = torch.from_numpy(W_full.astype(np.float32)).to(dev)
    idx_t = torch.from_numpy(whole_word_indices.astype(np.int64)).to(dev)
    w_bar = W_t[idx_t].mean(dim=0, keepdim=True)
    P_c = torch.from_numpy((P_bin - P_bin.mean(axis=0, keepdims=True)).astype(np.float32)).to(dev)
    C_tr = torch.from_numpy(C_train.astype(np.float32)).to(dev)
    C_va = torch.from_numpy(C_val.astype(np.float32)).to(dev)

    M = torch.nn.Parameter(torch.from_numpy(M_init.astype(np.float32)).to(dev))
    opt = torch.optim.Adam([M], lr=cfg.stage2_lr)

    best_val_kl = float("inf")
    best_M = M.detach().cpu().numpy().copy()

    def _kl_loss(C_batch: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            p_true = F.softmax(C_batch @ W_t.T, dim=-1)
        W_hat = W_t.clone()
        W_hat[idx_t] = P_c @ M.T + w_bar
        log_q = F.log_softmax(C_batch @ W_hat.T, dim=-1)
        return F.kl_div(log_q, p_true, reduction="batchmean")

    N_tr = C_tr.shape[0]
    for step in range(1, cfg.stage2_steps + 1):
        perm = torch.randint(0, N_tr, (cfg.stage2_batch_size,), device=dev)
        opt.zero_grad()
        kl = _kl_loss(C_tr[perm])
        M_hat = F.normalize(M, dim=0)
        # Stochastic coherence penalty on random column subset (exact tight-frame proxy)
        sub = torch.randperm(M.shape[1], device=dev)[:512]
        gram = M_hat[:, sub].T @ M_hat[:, sub]
        coh = ((gram - torch.eye(gram.shape[0], device=dev)) ** 2).mean()
        loss = kl + cfg.coherence_weight * coh
        loss.backward()
        opt.step()

        if step % 200 == 0 or step == cfg.stage2_steps:
            with torch.no_grad():
                vkl = float(_kl_loss(C_va[: min(512, len(C_va))]).item())
            if vkl < best_val_kl:
                best_val_kl = vkl
                best_M = M.detach().cpu().numpy().copy()

    return best_M.astype(np.float32)
