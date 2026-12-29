"""Latent Concept Model (LCM): sparse binary concept codebook utilities and end-to-end recovery pipeline."""
from .codebook import BinaryCodebook, fit_static_p_bridge, fit_static_w_bridge
from .recover import (
    RecoveryConfig,
    recover_codebook_full,
    recover_codebook_stage1,
    refine_mixing_matrix_stage2,
    save_sparse_codebook,
)

__all__ = [
    "BinaryCodebook",
    "RecoveryConfig",
    "fit_static_p_bridge",
    "fit_static_w_bridge",
    "recover_codebook_full",
    "recover_codebook_stage1",
    "refine_mixing_matrix_stage2",
    "save_sparse_codebook",
]
