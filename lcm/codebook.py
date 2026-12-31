"""Clean loader and analysis utilities for the frozen Qwen3-4B binary concept codebook (P, M)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy.sparse import csr_matrix


@dataclass
class BinaryCodebook:
    """Sparse binary word-to-concept matrix P (V_w x K) and mixing matrix M (d x K)."""

    P: csr_matrix
    M: np.ndarray | None
    token_ids: np.ndarray
    words: list[str]
    word_to_row: dict[str, int]

    @classmethod
    def load(
        cls,
        codebook_dir: str | Path,
        tokenizer=None,
        model_id: str = "Qwen/Qwen3-4B-Base",
        load_M: bool = True,
    ) -> "BinaryCodebook":
        """Load W31d_P1b_BlobPruned_{P.npz, M_ft.npy} and whole_word_clean_indices.npy."""
        cdir = Path(codebook_dir)
        z = np.load(cdir / "W31d_P1b_BlobPruned_P.npz")
        shape = tuple(int(x) for x in z["shape"])
        P = csr_matrix(
            (np.ones(len(z["rows"]), dtype=np.int8), (z["rows"], z["cols"])),
            shape=shape,
        )
        token_ids = np.load(cdir / "whole_word_clean_indices.npy").astype(np.int64)
        M = None
        m_path = cdir / "W31d_P1b_BlobPruned_M_ft.npy"
        if load_M and m_path.exists():
            M = np.load(m_path).astype(np.float32)

        if tokenizer is None:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(model_id)

        words: list[str] = []
        word_to_row: dict[str, int] = {}
        for row, tid in enumerate(token_ids):
            w = tokenizer.decode([int(tid)]).strip()
            words.append(w)
            if w and w not in word_to_row:
                word_to_row[w] = row

        return cls(P=P, M=M, token_ids=token_ids, words=words, word_to_row=word_to_row)

    @property
    def n_words(self) -> int:
        return int(self.P.shape[0])

    @property
    def n_concepts(self) -> int:
        return int(self.P.shape[1])

    def active_atoms(self, word: str) -> list[int]:
        """Return sorted active binary concept IDs for a whole word."""
        row = self.word_to_row[word]
        return self.P[row].indices.tolist()

    def words_for_atom(self, atom_id: int, limit: int = 20) -> list[str]:
        """Return words activating a given binary concept atom ID."""
        col = self.P[:, atom_id].tocoo()
        return [self.words[int(r)] for r in col.row[:limit]]

    def atom_size(self, atom_id: int) -> int:
        return int(self.P[:, atom_id].nnz)

    def binary_word_algebra(
        self,
        positive: Iterable[str],
        negative: Iterable[str] = (),
        add_atoms: Iterable[int] = (),
        remove_atoms: Iterable[int] = (),
        top_k: int = 5,
        exclude_inputs: bool = True,
    ) -> list[tuple[str, float]]:
        """Rank vocabulary words by raw squared L2 distance in binary P (zero clipping).

        By default excludes the query words (standard Mikolov et al. 2013 analogy protocol);
        set exclude_inputs=False to rank across all 31,588 words unmasked (as in Figure 12).
        Matches Colab Section 4 identically.
        """
        target = np.zeros(self.n_concepts, dtype=np.float32)
        exclude_rows: set[int] = set()
        for w in positive:
            row = self.word_to_row[w]
            exclude_rows.add(row)
            target[self.P[row].indices] += 1.0
        for w in negative:
            row = self.word_to_row[w]
            exclude_rows.add(row)
            target[self.P[row].indices] -= 1.0
        for aid in add_atoms:
            target[aid] += 1.0
        for aid in remove_atoms:
            target[aid] -= 1.0
        row_nnz = np.asarray(self.P.sum(axis=1)).ravel().astype(np.float32)
        dots = np.asarray(self.P @ target).ravel().astype(np.float32)
        dists = row_nnz - 2.0 * dots + float(target @ target)
        if exclude_inputs:
            for row in exclude_rows:
                dists[row] = 1e9
        order = np.argsort(dists)[:top_k]
        return [(self.words[int(idx)], float(dists[int(idx)])) for idx in order]


def fit_static_w_bridge(WA: np.ndarray, WB: np.ndarray, lam_frac: float = 0.02) -> np.ndarray:
    """Fit static continuous bridge T_{B->A} (d_A x d_B) from matched whole-word embeddings."""
    WA_c = (WA - WA.mean(0, keepdims=True)).astype(np.float64)
    WB_c = (WB - WB.mean(0, keepdims=True)).astype(np.float64)
    G = WA_c.T @ WA_c
    lam = lam_frac * float(np.trace(G) / G.shape[0])
    T = np.linalg.solve(G + lam * np.eye(G.shape[0]), WA_c.T @ WB_c)
    return T.astype(np.float32)


def fit_static_p_bridge(
    WA: np.ndarray,
    WB: np.ndarray,
    P_shared: csr_matrix,
    lam_p: float = 5.0,
    lam_m_frac: float = 0.02,
    n_cg_iter: int = 40,
) -> np.ndarray:
    """Fit static zero-shot concept bridge T_{B->A}^{(P)} = (M_A M_A^T + lam I)^{-1} M_A M_B^T.

    Requires only frozen whole-word embeddings (WA, WB) and shared binary codebook P_shared
    (zero forward passes and zero labeled target data on Model B).
    """
    import torch

    dev = (
        torch.device("cuda")
        if torch.cuda.is_available()
        else (torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu"))
    )
    P_t = torch.from_numpy(P_shared.toarray().astype(np.float32)).to(dev)
    P_t -= P_t.mean(dim=0, keepdim=True)
    WA_t = torch.from_numpy((WA - WA.mean(0, keepdims=True)).astype(np.float32)).to(dev)
    WB_t = torch.from_numpy((WB - WB.mean(0, keepdims=True)).astype(np.float32)).to(dev)

    def _solve_cg(B_rhs: torch.Tensor) -> torch.Tensor:
        R = P_t.T @ B_rhs
        X = torch.zeros_like(R)
        P_cg = R.clone()
        rsold = (R * R).sum(dim=0, keepdim=True)
        for _ in range(n_cg_iter):
            AP = P_t.T @ (P_t @ P_cg) + lam_p * P_cg
            alpha = rsold / ((P_cg * AP).sum(dim=0, keepdim=True) + 1e-12)
            X += alpha * P_cg
            R -= alpha * AP
            rsnew = (R * R).sum(dim=0, keepdim=True)
            P_cg = R + (rsnew / (rsold + 1e-12)) * P_cg
            rsold = rsnew
        return X

    MA = _solve_cg(WA_t).T.cpu().double().numpy()
    MB = _solve_cg(WB_t).T.cpu().double().numpy()
    Gm = MA @ MA.T
    lam_m = lam_m_frac * float(np.trace(Gm) / Gm.shape[0])
    T_p = np.linalg.solve(Gm + lam_m * np.eye(Gm.shape[0]), MA @ MB.T)
    return T_p.astype(np.float32)
