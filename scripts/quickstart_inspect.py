#!/usr/bin/env python3
"""30-second quickstart: load the frozen Qwen3-4B binary codebook (P, M), inspect showcased atoms,
and run live binary word algebra directly from the sparse binary matrix P.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from lcm import BinaryCodebook


SHOWCASED_ATOMS = [
    (8080,  "Royalty"),
    (5528,  "Noble"),
    (2977,  "Monarch"),
    (13751, "Male"),
    (9140,  "Female"),
    (10906, "Ordinary Person"),
    (10440, "Pet / Animal"),
    (9862,  "Plural"),
    (10540, "British English"),
    (1667,  "Positive Sentiment"),
    (1307,  "Negative Sentiment"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect the frozen Qwen3-4B LCM binary codebook.")
    parser.add_argument(
        "--codebook-dir",
        type=Path,
        default=Path("../hf_qwen3_4b_lcm_codebook"),
        help="Path to directory containing W31d_P1b_BlobPruned_{P.npz,M_ft.npy} and whole_word_clean_indices.npy",
    )
    args = parser.parse_args()

    cb = BinaryCodebook.load(args.codebook_dir, load_M=True)
    bits_per_word = np.asarray(cb.P.sum(axis=1)).ravel()
    print(f"Loaded Qwen3-4B binary codebook P: {cb.n_words:,} whole words x {cb.n_concepts:,} concepts")
    print(f"  Mean active bits/word : {bits_per_word.mean():.2f} ({100.0 * (1.0 - bits_per_word.mean() / cb.n_concepts):.2f}% sparse)")
    print(f"  Dead words (0 bits)   : {int((bits_per_word == 0).sum())}")
    if cb.M is not None:
        print(f"  Mixing matrix M shape : {tuple(cb.M.shape)} ({cb.M.dtype})")

    print("\n=== Showcased Unsupervised Concept Atoms (Blog Part I) ===")
    for aid, label in SHOWCASED_ATOMS:
        sample = cb.words_for_atom(aid, limit=8)
        print(f"  Atom #{aid:<5d} ({label:<18s} | {cb.atom_size(aid):4d} words): {', '.join(sample)}")

    print("\n=== Binary Word Algebra Directly in P (Squared L2 Distance, Excluding Query Words — Standard Mikolov Protocol) ===")
    for desc, pos, neg in [
        ("dogs - dog + cat",       ["dogs", "cat"],      ["dog"]),
        ("king - man + woman",     ["king", "woman"],    ["man"]),
        ("Tokyo - Japan + France", ["Tokyo", "France"],  ["Japan"]),
    ]:
        top = cb.binary_word_algebra(pos, neg, top_k=5, exclude_inputs=True)
        top_str = ", ".join(f"{w} (d²={int(round(d))})" for w, d in top)
        print(f"  {desc:<26s} -> {top_str}")


if __name__ == "__main__":
    main()
