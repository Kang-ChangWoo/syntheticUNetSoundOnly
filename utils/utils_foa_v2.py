"""
FOA V2 utilities for SH Order-5 ambisonics.

Extends V1 FOA utilities to handle 36 SH coefficients (order 5),
where only the first 4 (FOA: W, Y, Z, X) have ground-truth supervision
and the remaining 32 higher-order coefficients are learned.

Provides:
    - FOA target extraction (first 4 channels from energy maps)
    - SH coefficient validation for order 5
    - ACN channel labels for all 36 channels
"""

import math
import numpy as np
import torch


# ACN labels for SH order 5 (36 channels)
ACN_LABELS_SH5 = {
    0: "W",      # Order 0
    1: "Y", 2: "Z", 3: "X",  # Order 1 (FOA)
    4: "V", 5: "T", 6: "R", 7: "S", 8: "U",  # Order 2
    9: "Q", 10: "O", 11: "M", 12: "K", 13: "L", 14: "N", 15: "P",  # Order 3
    16: "c16", 17: "c17", 18: "c18", 19: "c19", 20: "c20",
    21: "c21", 22: "c22", 23: "c23", 24: "c24",  # Order 4
    25: "c25", 26: "c26", 27: "c27", 28: "c28", 29: "c29",
    30: "c30", 31: "c31", 32: "c32", 33: "c33", 34: "c34", 35: "c35",  # Order 5
}

# FOA channel indices (guided)
FOA_INDICES = [0, 1, 2, 3]
FOA_LABELS = ["W", "Y", "Z", "X"]

# HOA channel indices (learned)
HOA_INDICES = list(range(4, 36))


def extract_foa_target_from_energy_map(energy_map: torch.Tensor) -> torch.Tensor:
    """
    Extract scalar FOA target vector from per-component energy maps.

    Only the first 4 channels (FOA) are used as GT targets.
    The dataset provides energy_map of shape (B, 4, H, W) for FOA.

    Args:
        energy_map: (B, 4, H, W) per-component energy maps from dataset
    Returns:
        (B, 4) FOA target coefficients
    """
    return energy_map.mean(dim=(2, 3))  # (B, 4)


def validate_foa_targets(foa_targets: torch.Tensor, warn: bool = True) -> bool:
    """
    Sanity-check a batch of FOA target vectors.

    Args:
        foa_targets: (B, 4) tensor
        warn: If True, print warnings instead of raising
    Returns:
        True if all checks pass
    """
    ok = True

    if foa_targets.dim() != 2 or foa_targets.shape[1] != 4:
        msg = f"FOA target shape must be (B, 4), got {foa_targets.shape}"
        if warn:
            print(f"WARNING: {msg}")
            ok = False
        else:
            raise ValueError(msg)

    if torch.isnan(foa_targets).any() or torch.isinf(foa_targets).any():
        msg = "FOA targets contain NaN or Inf"
        if warn:
            print(f"WARNING: {msg}")
            ok = False
        else:
            raise ValueError(msg)

    norms = foa_targets.norm(dim=1)
    if (norms < 1e-8).all():
        msg = "All FOA targets are near-zero — check data pipeline"
        if warn:
            print(f"WARNING: {msg}")
            ok = False
        else:
            raise ValueError(msg)

    if (norms > 100.0).any():
        msg = f"FOA target norms very large (max={norms.max().item():.2f}) — consider normalising"
        if warn:
            print(f"WARNING: {msg}")
            ok = False
        else:
            raise ValueError(msg)

    return ok


def validate_sh_coefficients(sh_coeffs: torch.Tensor, sh_dim: int = 36,
                              warn: bool = True) -> bool:
    """
    Sanity-check a batch of SH coefficient vectors.

    Args:
        sh_coeffs: (B, sh_dim) tensor
        sh_dim: Expected number of SH channels
        warn: If True, print warnings instead of raising
    Returns:
        True if all checks pass
    """
    ok = True

    if sh_coeffs.dim() != 2 or sh_coeffs.shape[1] != sh_dim:
        msg = f"SH coeff shape must be (B, {sh_dim}), got {sh_coeffs.shape}"
        if warn:
            print(f"WARNING: {msg}")
            ok = False
        else:
            raise ValueError(msg)

    if torch.isnan(sh_coeffs).any() or torch.isinf(sh_coeffs).any():
        msg = "SH coefficients contain NaN or Inf"
        if warn:
            print(f"WARNING: {msg}")
            ok = False
        else:
            raise ValueError(msg)

    return ok


def acn_order(acn: int) -> int:
    """Get the SH order n for a given ACN index."""
    return int(math.floor(math.sqrt(acn)))


def get_channels_for_order(order: int):
    """Get the ACN indices for a given SH order."""
    start = order ** 2
    end = (order + 1) ** 2
    return list(range(start, end))
