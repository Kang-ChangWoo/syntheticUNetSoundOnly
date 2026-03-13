"""
AudioDepthFOA V2: Joint Audio Depth Estimation with SH Order-5 Ambisonics.

Key differences from V1:
- SH order 5 (36 coefficients) instead of order 1 (4 coefficients)
- Only the first 4 coefficients (FOA: W, Y, Z, X) are guided by GT
- Remaining 32 higher-order coefficients are learned via histogram alignment
- ChannelScaleShift replaced by MLP-based DeepScaleShift with more dimensions
- SH5 basis for spatial map reconstruction before histogram comparison

Architecture:
    Spec (B, 2, F, T) -> Encoder -> Bottleneck
                                       |
                           +-----------+-----------+
                           |                       |
                       Decoder                 SH Branch
                           |              pool -> proj -> heads
                    Depth (B,1,H,W)       FOA (B,4) [guided]
                           |              HOA (B,32) [learned]
                    project_depth_to_sh5   |
                           |          DeepScaleShift(cat(FOA,HOA))
                     depth_sh (B,1,H,W)        |
                           |              reconstruct SH5
                           |                   |
                           +-- histogram alignment loss --+

SH coefficients (ACN order, SN3D normalisation):
    Order 0:  Ch0   W    = Y_0^0
    Order 1:  Ch1-3 Y,Z,X = Y_1^{-1}, Y_1^0, Y_1^1    (FOA - guided)
    Order 2:  Ch4-8                                      (learned)
    Order 3:  Ch9-15                                     (learned)
    Order 4:  Ch16-24                                    (learned)
    Order 5:  Ch25-35                                    (learned)
"""

import math
import functools
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scipy.special import lpmv
from scipy.special import factorial as sp_factorial


# ==========================================
# SH basis computation (general order)
# ==========================================

def _acn_to_nm(acn):
    """Convert ACN (Ambisonic Channel Number) to (order n, degree m)."""
    n = int(math.floor(math.sqrt(acn)))
    m = acn - n * n - n
    return n, m


def _sn3d_norm(n, m):
    """SN3D normalization factor."""
    m_abs = abs(m)
    delta = 1.0 if m == 0 else 0.0
    return math.sqrt((2.0 - delta) * sp_factorial(n - m_abs, exact=True)
                     / sp_factorial(n + m_abs, exact=True))


def _real_sh_sn3d_np(acn, elevation, azimuth):
    """Compute real SH basis function at given points (numpy)."""
    n, m = _acn_to_nm(acn)
    m_abs = abs(m)
    N = _sn3d_norm(n, m)
    P = (-1)**m_abs * lpmv(m_abs, n, np.sin(elevation))
    if m > 0:
        return N * P * np.cos(m * azimuth)
    elif m == 0:
        return N * P
    else:
        return N * P * np.sin(m_abs * azimuth)


def sh_basis_erp(max_order: int, H: int, W: int, dtype=torch.float32):
    """
    Compute real SH basis functions up to given order on ERP grid.

    Args:
        max_order: Maximum SH order (e.g., 5 for 36 coefficients)
        H, W: ERP grid dimensions
        dtype: Output tensor dtype

    Returns:
        Tensor of shape [(max_order+1)^2, H, W]
    """
    n_ch = (max_order + 1) ** 2

    # ERP grid: theta (colatitude) in [0, pi], phi (longitude) in [-pi, pi]
    theta = np.linspace(0, np.pi, H)
    phi = np.linspace(-np.pi, np.pi, W)
    phi_grid, theta_grid = np.meshgrid(phi, theta)

    # Convert colatitude to elevation for SH computation
    elevation = np.pi / 2 - theta_grid  # [-pi/2, pi/2]
    azimuth = phi_grid

    basis = np.zeros((n_ch, H, W), dtype=np.float64)
    for q in range(n_ch):
        basis[q] = _real_sh_sn3d_np(q, elevation, azimuth)

    return torch.from_numpy(basis).to(dtype)


# ==========================================
# Deep Scale & Shift (MLP-based)
# ==========================================

class DeepScaleShift(nn.Module):
    """
    MLP-based per-channel affine transform with residual connection.

    Maps SH coefficients from energy domain to depth SH domain using
    a learnable nonlinear transform. More expressive than simple
    per-channel scale+shift (V1's ChannelScaleShift).

    Architecture (wider & deeper than V1):
        input (B, n_ch) -> LayerNorm
                        -> Linear(n_ch, hidden_dim) -> GELU -> Dropout
                        -> [Linear(hidden_dim, hidden_dim) -> GELU -> Dropout] x (n_layers-1)
                        -> Linear(hidden_dim, n_ch) -> output (B, n_ch)
        + per-channel affine residual: gamma * x + beta
        + per-channel learned gate for smooth blending

    Initialized near identity for stable training start.

    Default: hidden_dim=256, n_hidden_layers=4 for richer nonlinear mapping.
    """

    def __init__(self, n_channels: int = 36, hidden_dim: int = 256,
                 n_hidden_layers: int = 4, dropout: float = 0.1):
        super().__init__()
        self.n_channels = n_channels
        self.hidden_dim = hidden_dim
        self.n_hidden_layers = n_hidden_layers

        # MLP branch: wider hidden dim and more layers for richer transform
        layers = [nn.LayerNorm(n_channels)]
        in_dim = n_channels
        for i in range(n_hidden_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.GELU(),
            ])
            if dropout > 0 and i < n_hidden_layers - 1:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, n_channels))
        self.mlp = nn.Sequential(*layers)

        # Per-channel affine residual (initialized as identity)
        self.gamma = nn.Parameter(torch.ones(n_channels))
        self.beta = nn.Parameter(torch.zeros(n_channels))

        # Per-channel gate for smooth blending (starts near 0 = identity)
        self.gate = nn.Parameter(torch.zeros(n_channels))

        self._init_weights()

    def _init_weights(self):
        """Initialize MLP near zero so output starts as identity."""
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_channels) SH coefficient vector
        Returns:
            (B, n_channels) transformed coefficients
        """
        # Residual path (simple scale + shift)
        residual = x * self.gamma.unsqueeze(0) + self.beta.unsqueeze(0)

        # MLP path
        mlp_out = self.mlp(x)

        # Per-channel gated blend: sigmoid(gate) starts near 0.5 but init at 0
        alpha = torch.sigmoid(self.gate).unsqueeze(0)  # (1, n_channels)
        return (1 - alpha) * residual + alpha * mlp_out

    def extra_repr(self):
        return (f"n_channels={self.n_channels}, hidden_dim={self.hidden_dim}, "
                f"n_hidden_layers={self.n_hidden_layers}")


# ==========================================
# Main model
# ==========================================

class AudioDepthFOAV2Generator(nn.Module):
    """
    Non-recursive UNet with SH5 auxiliary branch and cross-modal histogram alignment.

    Key design:
    - Predicts 36 SH coefficients (order 5) from bottleneck
    - First 4 (FOA) have direct GT supervision
    - Remaining 32 (HOA) learn from histogram alignment with depth
    - DeepScaleShift maps all 36 coefficients to depth SH domain
    - SH5 reconstruction for higher-frequency spatial comparison
    """

    def __init__(self, cfg, input_nc=2, output_nc=1, num_downs=8, ngf=64,
                 use_dropout=False, proj_dim=128, foa_dim=4, sh_order=5,
                 scale_shift_hidden=128, scale_shift_layers=2,
                 H_erp=256, W_erp=512):
        super().__init__()

        self.num_downs = num_downs
        self.depth_norm = cfg.dataset.depth_norm
        self.proj_dim = proj_dim
        self.foa_dim = foa_dim
        self.sh_order = sh_order
        self.sh_dim = (sh_order + 1) ** 2  # 36 for order 5

        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
        use_bias = False

        # ---- SH basis buffer (ERP grid, order 5) ----
        basis = sh_basis_erp(sh_order, H_erp, W_erp, dtype=torch.float32)
        self.register_buffer("sh_basis", basis, persistent=False)  # [36, H, W]

        # ---- Deep Scale & Shift: energy domain -> depth domain ----
        self.scale_shift = DeepScaleShift(
            n_channels=self.sh_dim,
            hidden_dim=scale_shift_hidden,
            n_hidden_layers=scale_shift_layers,
        )

        # ---- Encoder ----
        self.enc0 = nn.Conv2d(input_nc, ngf, 4, 2, 1)

        encoder_layers = []
        in_ch = ngf
        for i in range(1, num_downs - 1):
            out_ch = min(ngf * (2 ** i), ngf * 8)
            encoder_layers.append(nn.Sequential(
                nn.LeakyReLU(0.2, True),
                nn.Conv2d(in_ch, out_ch, 4, 2, 1, bias=use_bias),
                norm_layer(out_ch),
            ))
            in_ch = out_ch
        self.encoders = nn.ModuleList(encoder_layers)

        self.enc_inner = nn.Sequential(
            nn.LeakyReLU(0.2, True),
            nn.Conv2d(in_ch, ngf * 8, 4, 2, 1),
        )

        # ---- SH Branch ----
        feat_dim = ngf * 8
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.audio_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, proj_dim),
        )

        # FOA head: predicts first 4 SH coefficients (order 0-1, guided)
        self.foa_head = nn.Sequential(
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, foa_dim),
        )

        # HOA head: predicts remaining SH coefficients (order 2-5, learned)
        hoa_dim = self.sh_dim - foa_dim  # 32
        self.hoa_head = nn.Sequential(
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, hoa_dim),
        )

        # ---- Decoder ----
        decoder_layers = []

        decoder_layers.append(nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 8, ngf * 8, 4, 2, 1, bias=use_bias),
            norm_layer(ngf * 8),
        ))

        for _ in range(num_downs - 5):
            layers = [
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 8 * 2, ngf * 8, 4, 2, 1, bias=use_bias),
                norm_layer(ngf * 8),
            ]
            if use_dropout:
                layers.append(nn.Dropout(0.5))
            decoder_layers.append(nn.Sequential(*layers))

        decoder_layers.append(nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 8 * 2, ngf * 4, 4, 2, 1, bias=use_bias),
            norm_layer(ngf * 4),
        ))
        decoder_layers.append(nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 4 * 2, ngf * 2, 4, 2, 1, bias=use_bias),
            norm_layer(ngf * 2),
        ))
        decoder_layers.append(nn.Sequential(
            nn.ReLU(True),
            nn.ConvTranspose2d(ngf * 2 * 2, ngf, 4, 2, 1, bias=use_bias),
            norm_layer(ngf),
        ))

        self.decoders = nn.ModuleList(decoder_layers)

        if self.depth_norm:
            self.dec_outer = nn.Sequential(
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 2, output_nc, 4, 2, 1),
                nn.Sigmoid(),
            )
        else:
            self.dec_outer = nn.Sequential(
                nn.ReLU(True),
                nn.ConvTranspose2d(ngf * 2, output_nc, 4, 2, 1),
                nn.ReLU(),
            )

    # ---- SH reconstruction utilities ----

    def reconstruct_from_coeffs(self, coeffs: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct spatial map from SH coefficients using basis.

        Args:
            coeffs: (B, sh_dim) SH coefficients (e.g., 36 for order 5)
        Returns:
            (B, 1, H, W) reconstructed map
        """
        # coeffs: [B, C], sh_basis: [C, H, W]
        # [B, C, 1, 1] * [1, C, H, W] -> sum -> [B, 1, H, W]
        return (coeffs[:, :, None, None] * self.sh_basis[None]).sum(dim=1, keepdim=True)

    def project_depth_to_sh(self, depth: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Project depth map onto SH basis (weighted least-squares on ERP grid).

        Uses sin(theta) weighting for ERP area correction.

        Args:
            depth: (B, 1, H, W) predicted depth
        Returns:
            (B, sh_dim) SH coefficients
        """
        basis = self.sh_basis  # [C, H, W]
        d = depth[:, 0:1, :, :]  # [B, 1, H, W]

        H = basis.shape[1]
        theta = torch.linspace(0, math.pi, H, device=basis.device, dtype=basis.dtype)
        sin_weight = torch.sin(theta)[:, None]  # [H, 1]

        w = sin_weight[None, None, :, :]  # [1, 1, H, 1] broadcast
        num = (w * d * basis[None]).sum(dim=(2, 3))  # [B, C]
        den = (w * basis[None] ** 2).sum(dim=(2, 3)) + eps  # [1, C]
        return num / den

    def forward(self, x, return_hist_maps=False):
        """
        Args:
            x: (B, 2, F, T) binaural spectrogram
            return_hist_maps: if True, return SH5 reconstructed maps for histogram comparison

        Returns:
            dict with keys:
                pred_depth:  (B, 1, H, W)
                foa_latent:  (B, proj_dim)
                pred_foa:    (B, foa_dim)     — first 4 SH coefficients (guided)
                pred_hoa:    (B, hoa_dim)     — remaining SH coefficients (learned)
                pred_sh:     (B, sh_dim)      — all SH coefficients concatenated

            If return_hist_maps=True, additionally:
                energy_recon_aligned: (B, 1, H, W) — SH → DeepScaleShift → SH recon
                depth_sh:             (B, 1, H, W) — pred_depth → SH projection
                depth_sh_coeffs:      (B, sh_dim)  — SH coeffs of pred_depth
                sh_aligned:           (B, sh_dim)  — scale-shifted SH coefficients
        """
        # ---- Encode ----
        enc_features = []
        h = self.enc0(x)
        enc_features.append(h)

        for enc in self.encoders:
            h = enc(h)
            enc_features.append(h)

        bottleneck = self.enc_inner(h)

        # ---- SH branch ----
        pooled = self.pool(bottleneck)
        foa_latent = self.audio_proj(pooled)
        pred_foa = self.foa_head(foa_latent)   # (B, 4) — guided
        pred_hoa = self.hoa_head(foa_latent)   # (B, 32) — learned

        # Concatenate to full SH vector
        pred_sh = torch.cat([pred_foa, pred_hoa], dim=1)  # (B, 36)

        # ---- Decode ----
        enc_reversed = enc_features[::-1]
        h = self.decoders[0](bottleneck)

        for i in range(len(self.decoders) - 1):
            h = torch.cat([enc_reversed[i], h], dim=1)
            h = self.decoders[i + 1](h)

        h = torch.cat([enc_reversed[-1], h], dim=1)
        pred_depth = self.dec_outer(h)

        out = {
            "pred_depth": pred_depth,
            "foa_latent": foa_latent,
            "pred_foa": pred_foa,
            "pred_hoa": pred_hoa,
            "pred_sh": pred_sh,
        }

        # ---- Cross-modal histogram maps (optional) ----
        if return_hist_maps:
            # 1. Scale+shift all SH coeffs to depth domain
            sh_aligned = self.scale_shift(pred_sh)  # (B, 36)

            # 2. Reconstruct energy map from aligned SH coeffs (order 5)
            energy_recon_aligned = self.reconstruct_from_coeffs(sh_aligned)  # (B, 1, H, W)

            # 3. Project pred_depth to SH coeffs and reconstruct
            depth_sh_coeffs = self.project_depth_to_sh(pred_depth)  # (B, 36)
            depth_sh = self.reconstruct_from_coeffs(depth_sh_coeffs)  # (B, 1, H, W)

            out["energy_recon_aligned"] = energy_recon_aligned
            out["depth_sh"] = depth_sh
            out["depth_sh_coeffs"] = depth_sh_coeffs
            out["sh_aligned"] = sh_aligned

        return out
