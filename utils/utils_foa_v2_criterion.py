"""
Loss functions for the AudioDepthFOA V2 multi-task model (SH Order 5).

Key difference from V1:
- FOA loss only applies to the first 4 guided channels
- HOA channels (5-36) learn through histogram alignment only
- Histogram alignment uses SH5 reconstruction (higher frequency detail)

Provides:
    FOAGuidedLoss          — L1 + cosine on guided FOA channels only
    SH5HistogramAlignmentLoss — Alignment between SH5-reconstructed maps
    AudioDepthFOAV2Loss    — Combined depth + FOA + histogram alignment
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FOAGuidedLoss(nn.Module):
    """
    Loss for the guided FOA channels (first 4 SH coefficients: W, Y, Z, X).

    Only these channels have ground-truth supervision. The remaining
    higher-order channels learn indirectly through histogram alignment.

    Combines:
    1. L1 loss on FOA coefficients (magnitude)
    2. Cosine similarity loss on the FOA vector (direction)
    """

    def __init__(self, use_cosine: bool = True, cosine_weight: float = 0.1):
        super().__init__()
        self.use_cosine = use_cosine
        self.cosine_weight = cosine_weight

    def forward(self, pred_foa: torch.Tensor, gt_foa: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_foa: (B, 4) predicted FOA coefficients (guided channels)
            gt_foa:   (B, 4) ground-truth FOA coefficients
        Returns:
            Scalar loss
        """
        l1 = F.l1_loss(pred_foa, gt_foa)
        if self.use_cosine:
            cos = 1.0 - F.cosine_similarity(pred_foa, gt_foa, dim=-1).mean()
            return l1 + self.cosine_weight * cos
        return l1

    def __repr__(self):
        return f"FOAGuidedLoss(use_cosine={self.use_cosine}, cosine_weight={self.cosine_weight})"


class SH5HistogramAlignmentLoss(nn.Module):
    """
    Cross-modal alignment loss between DeepScaleShift-ed SH5 energy map
    and SH5-projected depth map.

    Uses SH order 5 reconstruction for higher spatial frequency comparison
    compared to V1's SH1 reconstruction.

    Components:
    1. L1 loss on normalised maps (pixel-level alignment)
    2. Cosine similarity on flattened maps (structural alignment)
    3. Coefficient-level cosine (SH coefficient direction alignment)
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
                sh_aligned: torch.Tensor = None,
                depth_sh_coeffs: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            energy_recon_aligned: (B, 1, H, W) from DeepScaleShift(pred_sh) -> SH5 recon
            depth_sh:             (B, 1, H, W) from pred_depth -> SH5 projection
            sh_aligned:           (B, 36) DeepScaleShift-ed SH coefficients (optional)
            depth_sh_coeffs:      (B, 36) SH5 coefficients of pred_depth (optional)
        Returns:
            Scalar loss
        """
        e_norm = self._normalize_map(energy_recon_aligned)
        d_norm = self._normalize_map(depth_sh)

        # L1 on normalised maps
        loss = F.l1_loss(e_norm, d_norm)

        # Map-level cosine similarity
        if self.use_map_cosine:
            B = e_norm.shape[0]
            e_flat = e_norm.view(B, -1)
            d_flat = d_norm.view(B, -1)
            cos_map = 1.0 - F.cosine_similarity(e_flat, d_flat, dim=-1).mean()
            loss = loss + self.map_cosine_weight * cos_map

        # Coefficient-level cosine (all 36 SH coefficients)
        if self.use_coeff_cosine and sh_aligned is not None and depth_sh_coeffs is not None:
            cos_coeff = 1.0 - F.cosine_similarity(sh_aligned, depth_sh_coeffs, dim=-1).mean()
            loss = loss + self.coeff_cosine_weight * cos_coeff

        return loss

    def __repr__(self):
        return (f"SH5HistogramAlignmentLoss(map_cosine={self.use_map_cosine}, "
                f"map_cos_w={self.map_cosine_weight}, "
                f"coeff_cosine={self.use_coeff_cosine}, "
                f"coeff_cos_w={self.coeff_cosine_weight})")


class AudioDepthFOAV2Loss(nn.Module):
    """
    Combined multi-task loss for AudioDepthFOA V2 model.

    total = depth_weight * depth_loss
          + foa_weight * foa_loss              (guided FOA channels only)
          + hist_weight * (ambi_guide + depth_follow)  (SH5 alignment)
          + latent_reg_weight * ||sh_latent||^2

    Hierarchical alignment (when gt_depth_sh is provided):
      Level 1 — ambi_guide:   energy_recon_aligned vs gt_depth_sh
                Gradients -> DeepScaleShift + SH heads
      Level 2 — depth_follow: depth_sh vs energy_recon_aligned.detach()
                Gradients -> depth prediction branch only
    """

    def __init__(self, depth_criterion, foa_criterion=None,
                 depth_weight: float = 1.0,
                 foa_weight: float = 0.1,
                 hist_criterion=None,
                 hist_weight: float = 0.1,
                 latent_reg_weight: float = 0.0):
        super().__init__()

        self.depth_criterion = depth_criterion
        self.foa_criterion = foa_criterion if foa_criterion is not None else FOAGuidedLoss()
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
            outputs: dict from AudioDepthFOAV2Generator.forward()
            gt_depth: (B, 1, H, W) ground-truth depth
            gt_foa:   (B, 4) ground-truth FOA coefficients (guided only)
            gt_depth_sh:        (B, 1, H, W) SH5 reconstruction of GT depth (optional)
            gt_depth_sh_coeffs: (B, 36) SH5 coefficients of GT depth (optional)

        Returns:
            dict with keys: total, depth, foa, hist_align,
                            ambi_guide, depth_follow, latent_reg
        """
        pred_depth = outputs["pred_depth"]
        pred_foa = outputs["pred_foa"]
        foa_latent = outputs["foa_latent"]

        # ---- Depth loss ----
        depth_loss = self.depth_criterion(pred_depth, gt_depth)

        # ---- FOA loss (guided channels only) ----
        foa_loss = self.foa_criterion(pred_foa, gt_foa)

        # ---- Hierarchical SH5 alignment loss ----
        ambi_guide_loss = torch.tensor(0.0, device=pred_depth.device)
        depth_follow_loss = torch.tensor(0.0, device=pred_depth.device)
        hist_loss = torch.tensor(0.0, device=pred_depth.device)

        if (self.hist_criterion is not None
                and self.hist_weight > 0
                and "energy_recon_aligned" in outputs):

            energy_recon = outputs["energy_recon_aligned"]
            depth_sh = outputs["depth_sh"]
            sh_aligned = outputs.get("sh_aligned")
            depth_sh_coeffs = outputs.get("depth_sh_coeffs")

            if gt_depth_sh is not None:
                # Level 1: DeepScaleShift-ed SH -> match GT depth SH
                # Grads flow to DeepScaleShift + FOA/HOA heads
                ambi_guide_loss = self.hist_criterion(
                    energy_recon, gt_depth_sh,
                    sh_aligned, gt_depth_sh_coeffs,
                )

                # Level 2: pred depth SH -> follow aligned SH (detached)
                # Grads flow to depth branch only
                depth_follow_loss = self.hist_criterion(
                    energy_recon.detach(), depth_sh,
                    sh_aligned.detach() if sh_aligned is not None else None,
                    depth_sh_coeffs,
                )

                hist_loss = ambi_guide_loss + depth_follow_loss
            else:
                # Fallback: single-level alignment
                hist_loss = self.hist_criterion(
                    energy_recon, depth_sh,
                    sh_aligned, depth_sh_coeffs,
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
        return (f"AudioDepthFOAV2Loss(depth_w={self.depth_weight}, "
                f"foa_w={self.foa_weight}, "
                f"hist_w={self.hist_weight}, "
                f"latent_reg_w={self.latent_reg_weight})")
