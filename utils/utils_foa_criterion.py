"""
Loss functions for the AudioDepthFOA multi-task model.

Provides:
    FOALoss                — L1 + optional cosine similarity for FOA supervision
    FOADirectionLoss       — Direction-only loss on (Y, Z, X) channels
    HistogramAlignmentLoss — L1 between two SH-reconstructed maps
    AudioDepthFOALoss      — Combined depth + FOA + hierarchical SH alignment loss

Hierarchical SH alignment:
    Level 1 (ambi_guide):   scale-shifted FOA  → match GT depth SH
    Level 2 (depth_follow): pred depth SH      → match aligned FOA (detached)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FOALoss(nn.Module):
    """
    Loss for First-Order Ambisonics coefficient prediction.

    Combines:
    1. L1 loss on raw FOA coefficients (captures magnitude)
    2. Cosine similarity loss on the FOA vector (captures direction)
    """

    def __init__(self, use_cosine: bool = True, cosine_weight: float = 0.1):
        super().__init__()
        self.use_cosine = use_cosine
        self.cosine_weight = cosine_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        l1 = F.l1_loss(pred, target)
        if self.use_cosine:
            cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
            return l1 + self.cosine_weight * cos
        return l1

    def __repr__(self):
        return f"FOALoss(use_cosine={self.use_cosine}, cosine_weight={self.cosine_weight})"


class FOADirectionLoss(nn.Module):
    """Direction-only loss using channels (Y, Z, X) = ACN indices 1, 2, 3."""

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_dir = pred[:, 1:]
        target_dir = target[:, 1:]
        return 1.0 - F.cosine_similarity(pred_dir, target_dir, dim=-1).mean()


class HistogramAlignmentLoss(nn.Module):
    """
    Cross-modal alignment loss between scale-shifted FOA energy map
    and SH1-projected depth map.

    The two maps live in different value spaces but share spatial structure.
    The model's ChannelScaleShift learns to map FOA coefficients to the
    depth SH coefficient space.  This loss encourages their reconstructed
    maps to match.

    Components:
    1. L1 loss (pixel-level alignment after normalisation)
    2. Cosine similarity (structural alignment, scale-invariant)
    3. Coefficient-level cosine (direction alignment of the 4 SH1 coefficients)
    """

    def __init__(self, use_map_cosine: bool = True, map_cosine_weight: float = 0.5,
                 use_coeff_cosine: bool = True, coeff_cosine_weight: float = 0.2):
        super().__init__()
        self.use_map_cosine = use_map_cosine
        self.map_cosine_weight = map_cosine_weight
        self.use_coeff_cosine = use_coeff_cosine
        self.coeff_cosine_weight = coeff_cosine_weight

    def _normalize_map(self, x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """Per-sample min-max normalise to [0, 1]."""
        B = x.shape[0]
        x_flat = x.view(B, -1)
        x_min = x_flat.min(dim=1, keepdim=True).values
        x_max = x_flat.max(dim=1, keepdim=True).values
        x_norm = (x_flat - x_min) / (x_max - x_min + eps)
        return x_norm.view_as(x)

    def forward(self, energy_recon_aligned: torch.Tensor,
                depth_sh: torch.Tensor,
                foa_aligned: torch.Tensor = None,
                depth_sh_coeffs: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            energy_recon_aligned: (B, 1, H, W) from ScaleShift(pred_foa) → SH1 recon
            depth_sh:             (B, 1, H, W) from pred_depth → SH1 projection
            foa_aligned:          (B, 4) scale-shifted FOA coefficients (optional)
            depth_sh_coeffs:      (B, 4) SH1 coefficients of pred_depth (optional)
        Returns:
            Scalar loss
        """
        # Normalise both maps to [0, 1] per sample for fair comparison
        e_norm = self._normalize_map(energy_recon_aligned)
        d_norm = self._normalize_map(depth_sh)

        # L1 on normalised maps
        loss = F.l1_loss(e_norm, d_norm)

        # Map-level cosine similarity (treats each map as a flattened vector)
        if self.use_map_cosine:
            B = e_norm.shape[0]
            e_flat = e_norm.view(B, -1)
            d_flat = d_norm.view(B, -1)
            cos_map = 1.0 - F.cosine_similarity(e_flat, d_flat, dim=-1).mean()
            loss = loss + self.map_cosine_weight * cos_map

        # Coefficient-level cosine (direction alignment of SH1 coefficients)
        if self.use_coeff_cosine and foa_aligned is not None and depth_sh_coeffs is not None:
            cos_coeff = 1.0 - F.cosine_similarity(foa_aligned, depth_sh_coeffs, dim=-1).mean()
            loss = loss + self.coeff_cosine_weight * cos_coeff

        return loss

    def __repr__(self):
        return (f"HistogramAlignmentLoss(map_cosine={self.use_map_cosine}, "
                f"map_cos_w={self.map_cosine_weight}, "
                f"coeff_cosine={self.use_coeff_cosine}, "
                f"coeff_cos_w={self.coeff_cosine_weight})")


class AudioDepthFOALoss(nn.Module):
    """
    Combined multi-task loss for AudioDepthFOA model with hierarchical
    SH alignment.

    total = depth_weight * depth_loss
          + foa_weight * foa_loss
          + hist_weight * (ambi_guide_loss + depth_follow_loss)
          + latent_reg_weight * ||foa_latent||^2    (optional)

    Hierarchical alignment (when gt_depth_sh is provided):
      Level 1 — ambi_guide:   energy_recon_aligned vs gt_depth_sh
                Gradients → ChannelScaleShift + FOA head
      Level 2 — depth_follow: depth_sh vs energy_recon_aligned.detach()
                Gradients → depth prediction branch only
    """

    def __init__(self, depth_criterion, foa_criterion=None,
                 depth_weight: float = 1.0,
                 foa_weight: float = 0.5,
                 hist_criterion=None,
                 hist_weight: float = 0.3,
                 latent_reg_weight: float = 0.0):
        super().__init__()

        self.depth_criterion = depth_criterion
        self.foa_criterion = foa_criterion if foa_criterion is not None else FOALoss()
        self.hist_criterion = hist_criterion
        self.depth_weight = depth_weight
        self.foa_weight = foa_weight
        self.hist_weight = hist_weight
        self.latent_reg_weight = latent_reg_weight

    def forward(self, outputs: dict, gt_depth: torch.Tensor,
                gt_foa: torch.Tensor,
                gt_depth_sh: torch.Tensor = None,
                gt_depth_sh_coeffs: torch.Tensor = None) -> dict:
        """
        Args:
            outputs: dict from AudioDepthFOAGenerator.forward()
            gt_depth: (B, 1, H, W) ground-truth depth
            gt_foa:   (B, 4) ground-truth FOA coefficients
            gt_depth_sh:        (B, 1, H, W) SH1 reconstruction of GT depth (optional)
            gt_depth_sh_coeffs: (B, 4) SH1 coefficients of GT depth (optional)

        Returns:
            dict with keys: total, depth, foa, hist_align,
                            ambi_guide, depth_follow, latent_reg
        """
        pred_depth = outputs["pred_depth"]
        pred_foa = outputs["pred_foa"]
        foa_latent = outputs["foa_latent"]

        # ---- Depth loss ----
        depth_loss = self.depth_criterion(pred_depth, gt_depth)

        # ---- FOA loss ----
        foa_loss = self.foa_criterion(pred_foa, gt_foa)

        # ---- Hierarchical SH alignment loss ----
        ambi_guide_loss = torch.tensor(0.0, device=pred_depth.device)
        depth_follow_loss = torch.tensor(0.0, device=pred_depth.device)
        hist_loss = torch.tensor(0.0, device=pred_depth.device)

        if (self.hist_criterion is not None
                and self.hist_weight > 0
                and "energy_recon_aligned" in outputs):

            energy_recon = outputs["energy_recon_aligned"]
            depth_sh = outputs["depth_sh"]
            foa_aligned = outputs.get("foa_aligned")
            depth_sh_coeffs = outputs.get("depth_sh_coeffs")

            if gt_depth_sh is not None:
                # Level 1: scale-shifted FOA → match GT depth SH
                # Grads flow to ChannelScaleShift + FOA head
                ambi_guide_loss = self.hist_criterion(
                    energy_recon, gt_depth_sh,
                    foa_aligned, gt_depth_sh_coeffs,
                )

                # Level 2: pred depth SH → follow aligned FOA (detached)
                # Grads flow to depth branch only
                depth_follow_loss = self.hist_criterion(
                    energy_recon.detach(), depth_sh,
                    foa_aligned.detach() if foa_aligned is not None else None,
                    depth_sh_coeffs,
                )

                hist_loss = ambi_guide_loss + depth_follow_loss
            else:
                # Fallback: original single-level alignment
                hist_loss = self.hist_criterion(
                    energy_recon, depth_sh,
                    foa_aligned, depth_sh_coeffs,
                )

        # ---- Latent regularisation ----
        latent_reg = torch.tensor(0.0, device=pred_depth.device)
        if self.latent_reg_weight > 0:
            latent_reg = (foa_latent ** 2).mean()

        # ---- Total ----
        total = (self.depth_weight * depth_loss
                 + self.foa_weight * foa_loss
                 + self.hist_weight * hist_loss
                 + self.latent_reg_weight * latent_reg)

        return {
            "total": total,
            "depth": depth_loss,
            "foa": foa_loss,
            "hist_align": hist_loss,
            "ambi_guide": ambi_guide_loss,
            "depth_follow": depth_follow_loss,
            "latent_reg": latent_reg,
        }

    def __repr__(self):
        return (f"AudioDepthFOALoss(depth_w={self.depth_weight}, "
                f"foa_w={self.foa_weight}, "
                f"hist_w={self.hist_weight}, "
                f"latent_reg_w={self.latent_reg_weight})")
