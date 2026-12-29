"""Latent Concept Model (LCM): sparse binary concept codebook utilities and Algorithm 1 recovery."""
from .codebook import BinaryCodebook, fit_static_p_bridge, fit_static_w_bridge
from .recover import RecoveryConfig, recover_codebook_stage1, refine_mixing_matrix_stage2

__all__ = [
    "BinaryCodebook",
    "RecoveryConfig",
    "fit_static_p_bridge",
    "fit_static_w_bridge",
    "recover_codebook_stage1",
    "refine_mixing_matrix_stage2",
]
