"""
FOA (First-Order Ambisonics) utilities.

First-Order Ambisonics encodes a sound field using 4 channels (ACN order, SN3D):
    Ch0  W  = Y_0^0   (omnidirectional / pressure)
    Ch1  Y  = Y_1^-1  (front-back axis)
    Ch2  Z  = Y_1^0   (up-down axis)
    Ch3  X  = Y_1^1   (left-right axis)

This module provides:
    - FOA encoding from direction
    - Direction vector extraction
    - Energy computation
    - Target validation & normalisation
    - Ground-truth FOA extraction from per-component energy maps
"""

import math
import numpy as np
import torch


# ACN (Ambisonic Channel Number) labels
ACN_LABELS = {0: "W", 1: "Y", 2: "Z", 3: "X"}


def foa_from_direction(azimuth: float, elevation: float, gain: float = 1.0) -> np.ndarray:
    """
    Compute FOA encoding vector for a single point source (SN3D convention).

    Args:
        azimuth:   Horizontal angle in radians (0 = front, pi/2 = left)
        elevation: Vertical angle in radians (0 = horizon, pi/2 = up)
        gain:      Source amplitude

    Returns:
        (4,) array [W, Y, Z, X] in ACN/SN3D convention
    """
    W = gain
    Y = gain * np.sin(azimuth) * np.cos(elevation)
    Z = gain * np.sin(elevation)
    X = gain * np.cos(azimuth) * np.cos(elevation)
    return np.array([W, Y, Z, X], dtype=np.float32)


def foa_direction_vector(foa: torch.Tensor) -> torch.Tensor:
    """
    Extract the unit direction vector from FOA coefficients.

    Directional part is (X, Y, Z) = ACN channels (3, 1, 2).

    Args:
        foa: (B, 4) or (4,) tensor [W, Y, Z, X]
    Returns:
        (B, 3) or (3,) unit direction vector [X, Y, Z]
    """
    if foa.dim() == 1:
        xyz = foa[[3, 1, 2]]
        return xyz / (xyz.norm(dim=0, keepdim=True) + 1e-8)
    xyz = foa[:, [3, 1, 2]]
    return xyz / (xyz.norm(dim=1, keepdim=True) + 1e-8)


def foa_energy(foa: torch.Tensor) -> torch.Tensor:
    """
    Compute total energy of an FOA signal: sum of squared coefficients.

    Args:
        foa: (B, 4) tensor
    Returns:
        (B,) energy per sample
    """
    return (foa ** 2).sum(dim=-1)


def extract_foa_target_from_energy_map(energy_map: torch.Tensor) -> torch.Tensor:
    """
    Extract a scalar FOA target vector from per-component energy maps.

    The dataset provides energy_map of shape (B, 4, H, W) where each channel
    is the per-component spatial energy: c_q * Y_q(theta, phi).
    We collapse each channel to a single scalar via spatial mean, yielding
    a (B, 4) FOA coefficient vector suitable for supervision.

    Args:
        energy_map: (B, 4, H, W) per-component energy maps from dataset
    Returns:
        (B, 4) FOA target coefficients
    """
    return energy_map.mean(dim=(2, 3))  # (B, 4)


def validate_foa_targets(foa_targets: torch.Tensor, warn: bool = True) -> bool:
    """
    Sanity-check a batch of FOA target vectors.

    Checks:
    1. Shape is (B, 4)
    2. No NaN / Inf values
    3. Magnitudes within reasonable range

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


def normalise_foa(foa: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    L2-normalise FOA vectors (useful for direction-only supervision).

    Args:
        foa: (B, 4) tensor
        eps: Small value for numerical stability
    Returns:
        (B, 4) L2-normalised tensor
    """
    return foa / (foa.norm(dim=-1, keepdim=True) + eps)
