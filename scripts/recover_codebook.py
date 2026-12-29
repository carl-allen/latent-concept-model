#!/usr/bin/env python3
"""Run the complete end-to-end LCM binary codebook recovery pipeline from frozen W, C, and whole-word indices."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from lcm.recover import RecoveryConfig, recover_codebook_full, save_sparse_codebook


def main() -> None:
    parser = argparse.ArgumentParser(description="Recover sparse binary codebook P and mixing matrix M from frozen W and C.")
    parser.add_argument("--W", type=Path, required=True, help="Path to frozen unembedding matrix W.npy of shape (V, d).")
    parser.add_argument("--C", type=Path, required=True, help="Path to unlabeled context states C.npy of shape (N, d).")
    parser.add_argument("--indices", type=Path, required=True, help="Path to whole_word_clean_indices.npy of shape (V_w,).")
    parser.add_argument("--out-dir", type=Path, required=True, help="Directory to write recovered P.npz, M_ft.npy, and summary.json.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('cuda', 'mps', 'cpu').")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    W = np.load(args.W).astype(np.float32)
    C = np.load(args.C).astype(np.float32)
    idx = np.load(args.indices).astype(np.int64)

    cfg = RecoveryConfig(seed=args.seed)
    P_bin, M_ft, summary = recover_codebook_full(W, C, idx, cfg=cfg, device=args.device)

    save_sparse_codebook(args.out_dir / "W31d_P1b_BlobPruned_P.npz", P_bin)
    np.save(args.out_dir / "W31d_P1b_BlobPruned_M_ft.npy", M_ft)
    (args.out_dir / "recovery_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved recovered codebook -> {args.out_dir}\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
