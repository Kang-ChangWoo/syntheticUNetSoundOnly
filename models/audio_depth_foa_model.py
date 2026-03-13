"""
AudioDepthFOA: Joint Audio Depth Estimation and First-Order Ambisonics Prediction.

Multi-task UNet that jointly predicts:
1. Monocular depth from binaural audio spectrograms
2. First-Order Ambisonics (FOA) coefficients (W, Y, Z, X) from bottleneck features

Additionally reconstructs SH1 maps from both domains for cross-modal comparison:
- energy_recon: FOA coefficients → SH1 basis → spatial energy map
- depth_sh:     pred_depth → SH1 projection → low-frequency depth map
A learnable per-channel ScaleShift aligns the energy domain to the depth domain.

Architecture:
    Spec (B, 2, F, T) -> Encoder -> Bottleneck
                                       |
                           +-----------+-----------+
                           |                       |
                       Decoder                 FOA Branch
                           |                  pool -> proj -> head
                    Depth (B,1,H,W)         FOA (B,4) + Latent (B, proj_dim)
                           |                       |
                    project_depth_to_sh1    ScaleShift(foa) -> reconstruct
                           |                       |
                     depth_sh (B,1,H,W)     energy_recon_aligned (B,1,H,W)
                           |                       |
                           +---- histogram alignment loss ----+

FOA coefficients (ACN order, SN3D normalisation):
    W  = Y_0^0   (omnidirectional / pressure)
    Y  = Y_1^-1  (front-back)
    Z  = Y_1^0   (up-down)
    X  = Y_1^1   (left-right)
"""

import math
import functools
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# SH1 basis on ERP grid
# ==========================================

def sh1_basis_erp(H: int, W: int, device=None, dtype=torch.float32):
    """
    Real SH basis (l<=1) on ERP grid.
    Returns: [4, H, W] for [Y00, Y1-1, Y10, Y11].
    """
    ys = torch.linspace(0, math.pi, H, device=device, dtype=dtype)
    xs = torch.linspace(-math.pi, math.pi, W, device=device, dtype=dtype)
    theta, phi = torch.meshgrid(ys, xs, indexing="ij")

    Y00 = torch.ones_like(theta)
    Y1m1 = torch.sin(theta) * torch.sin(phi)
    Y10 = torch.cos(theta)
    Y11 = torch.sin(theta) * torch.cos(phi)

    return torch.stack([Y00, Y1m1, Y10, Y11], dim=0)


# ==========================================
# Per-channel Scale & Shift
# ==========================================

class ChannelScaleShift(nn.Module):
    """
    Learnable per-channel affine transform: y_q = gamma_q * x_q + beta_q.

    Maps FOA coefficients from the energy domain to the depth SH domain.
    Initialised to identity (gamma=1, beta=0) so it starts as a no-op.
    """

    def __init__(self, n_channels: int = 4):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(n_channels))
        self.beta = nn.Parameter(torch.zeros(n_channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, n_channels) coefficient vector
        Returns:
            (B, n_channels) scaled and shifted
        """
        return x * self.gamma.unsqueeze(0) + self.beta.unsqueeze(0)

    def extra_repr(self):
        return f"n_channels={self.gamma.shape[0]}"


# ==========================================
# Main model
# ==========================================

class AudioDepthFOAGenerator(nn.Module):
    """
    Non-recursive UNet with FOA auxiliary branch and cross-modal histogram alignment.

    The encoder/decoder follows the Pix2Pix UNet pattern.
    The FOA branch taps the bottleneck via adaptive average pooling.
    A ChannelScaleShift module aligns FOA-reconstructed energy maps to
    SH1-projected depth maps for cross-modal comparison.
    """

    def __init__(self, cfg, input_nc=2, output_nc=1, num_downs=8, ngf=64,
                 use_dropout=False, proj_dim=128, foa_dim=4,
                 H_erp=256, W_erp=512):
        super().__init__()

        self.num_downs = num_downs
        self.depth_norm = cfg.dataset.depth_norm
        self.proj_dim = proj_dim
        self.foa_dim = foa_dim

        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
        use_bias = False

        # ---- SH1 basis buffer (ERP grid) ----
        basis = sh1_basis_erp(H_erp, W_erp, device="cpu")
        self.register_buffer("sh1_basis", basis, persistent=False)  # [4, H, W]

        # ---- Scale & Shift: energy domain -> depth domain ----
        self.scale_shift = ChannelScaleShift(n_channels=foa_dim)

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

        # ---- FOA Branch ----
        feat_dim = ngf * 8
        self.pool = nn.AdaptiveAvgPool2d(1)

        self.audio_proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, feat_dim),
            nn.BatchNorm1d(feat_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feat_dim, proj_dim),
        )

        self.foa_head = nn.Sequential(
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, foa_dim),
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

    # ---- SH1 reconstruction utilities ----

    def reconstruct_from_coeffs(self, coeffs: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct spatial map from SH1 coefficients using basis.

        Args:
            coeffs: (B, 4) SH1 coefficients
        Returns:
            (B, 1, H, W) reconstructed map
        """
        # coeffs: [B, 4], sh1_basis: [4, H, W]
        # [B, 4, 1, 1] * [1, 4, H, W] -> [B, 4, H, W] -> sum -> [B, 1, H, W]
        return (coeffs[:, :, None, None] * self.sh1_basis[None]).sum(dim=1, keepdim=True)

    def project_depth_to_sh1(self, depth: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        """
        Project depth map onto SH1 basis (weighted least-squares on ERP grid).

        For ERP, each pixel covers solid angle proportional to sin(theta),
        so we weight by sin(theta) ≈ the absolute value of the Y10 basis
        (which is cos(theta), but we need sin(theta) for the area element).

        Args:
            depth: (B, 1, H, W) predicted depth
        Returns:
            (B, 4) SH1 coefficients
        """
        basis = self.sh1_basis  # [4, H, W]
        d = depth[:, 0:1, :, :]  # [B, 1, H, W]

        # Solid-angle weight for ERP: sin(theta), theta in [0, pi]
        H = basis.shape[1]
        theta = torch.linspace(0, math.pi, H, device=basis.device, dtype=basis.dtype)
        sin_weight = torch.sin(theta)[:, None]  # [H, 1]

        # Weighted projection: c_q = sum(w * d * Y_q) / sum(w * Y_q^2)
        w = sin_weight[None, None, :, :]  # [1, 1, H, 1] broadcast
        num = (w * d * basis[None]).sum(dim=(2, 3))  # [B, 4]
        den = (w * basis[None] ** 2).sum(dim=(2, 3)) + eps  # [1, 4]
        return num / den

    def forward(self, x, return_hist_maps=False):
        """
        Args:
            x: (B, 2, F, T) binaural spectrogram
            return_hist_maps: if True, also return reconstructed maps for
                              histogram comparison (adds overhead)

        Returns:
            dict with keys:
                pred_depth:  (B, 1, H, W)
                foa_latent:  (B, proj_dim)
                pred_foa:    (B, foa_dim)

            If return_hist_maps=True, additionally:
                energy_recon_aligned: (B, 1, H, W) — FOA → ScaleShift → SH1 recon
                depth_sh:             (B, 1, H, W) — pred_depth → SH1 projection
                depth_sh_coeffs:      (B, 4)       — SH1 coeffs of pred_depth
                foa_aligned:          (B, 4)       — scale-shifted FOA coefficients
        """
        # ---- Encode ----
        enc_features = []
        h = self.enc0(x)
        enc_features.append(h)

        for enc in self.encoders:
            h = enc(h)
            enc_features.append(h)

        bottleneck = self.enc_inner(h)

        # ---- FOA branch ----
        pooled = self.pool(bottleneck)
        foa_latent = self.audio_proj(pooled)
        pred_foa = self.foa_head(foa_latent)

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
        }

        # ---- Cross-modal histogram maps (optional) ----
        if return_hist_maps:
            # 1. Scale+shift FOA coeffs to depth domain
            foa_aligned = self.scale_shift(pred_foa)  # (B, 4)

            # 2. Reconstruct energy map from aligned FOA coeffs
            energy_recon_aligned = self.reconstruct_from_coeffs(foa_aligned)  # (B, 1, H, W)

            # 3. Project pred_depth to SH1 coeffs and reconstruct
            depth_sh_coeffs = self.project_depth_to_sh1(pred_depth)  # (B, 4)
            depth_sh = self.reconstruct_from_coeffs(depth_sh_coeffs)  # (B, 1, H, W)

            out["energy_recon_aligned"] = energy_recon_aligned
            out["depth_sh"] = depth_sh
            out["depth_sh_coeffs"] = depth_sh_coeffs
            out["foa_aligned"] = foa_aligned

        return out
