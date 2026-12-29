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

    print("\n=== Binary Word Algebra Directly in P ===")
    for desc, pos, neg, add_a, rem_a in [
        ("Japan - Country(#2386) + Capital(#5609)", ["Japan"], [], [5609], [2386]),
        ("dog + Plural(#9862)",                     ["dog"],   [], [9862], []),
        ("king - Male(#13751) + Female(#9140)",     ["king"],  [], [9140], [13751]),
    ]:
        top = cb.binary_word_algebra(pos, neg, add_atoms=add_a, remove_atoms=rem_a, top_k=5)
        top_str = ", ".join(f"{w} ({s:.2f})" for w, s in top)
        print(f"  {desc:<40s} -> {top_str}")


if __name__ == "__main__":
    main()
