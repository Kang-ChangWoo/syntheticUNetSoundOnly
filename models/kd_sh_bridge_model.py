"""
Knowledge Distillation via SH Bridge.

AudioSHBranch:  spec [B,2,H,W] -> predict SH coeffs -> energy map -> fuse -> depth
VisualSHBranch: rgb  [B,3,H,W] -> predict SH coeffs -> energy map -> fuse -> depth

Both branches share the same UNet + cross-attn architecture.
SH coefficients serve as the bridge for cross-modal distillation.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------
# SH Basis (order 1, 4 coefficients) on ERP grid
# ----------------------------------------------------------------
def sh1_basis_erp(H: int, W: int, device=None, dtype=torch.float32):
    ys = torch.linspace(0, math.pi, H, device=device, dtype=dtype)
    xs = torch.linspace(-math.pi, math.pi, W, device=device, dtype=dtype)
    theta, phi = torch.meshgrid(ys, xs, indexing="ij")
    Y00  = torch.ones_like(theta)
    Y1m1 = torch.sin(theta) * torch.sin(phi)
    Y10  = torch.cos(theta)
    Y11  = torch.sin(theta) * torch.cos(phi)
    return torch.stack([Y00, Y1m1, Y10, Y11], dim=0)  # [4, H, W]


# ----------------------------------------------------------------
# Building blocks (same as crossattn_fusion_model.py)
# ----------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not norm)]
        if norm:
            layers += [nn.BatchNorm2d(out_ch)]
        layers += [nn.LeakyReLU(0.2, inplace=True)]
        layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=not norm)]
        if norm:
            layers += [nn.BatchNorm2d(out_ch)]
        layers += [nn.LeakyReLU(0.2, inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class Down(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=not norm)
        self.norm = nn.BatchNorm2d(out_ch) if norm else nn.Identity()
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv = ConvBlock(out_ch, out_ch, norm=norm)

    def forward(self, x):
        x = self.act(self.norm(self.down(x)))
        return self.conv(x)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, norm=True, dropout=0.0):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 4, stride=2, padding=1, bias=not norm)
        self.norm = nn.BatchNorm2d(out_ch) if norm else nn.Identity()
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv = ConvBlock(out_ch + skip_ch, out_ch, norm=norm)

    def forward(self, x, skip):
        x = self.act(self.norm(self.up(x)))
        x = self.drop(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ----------------------------------------------------------------
# Bottleneck cross-attention (query=UNet feat, kv=energy map)
# ----------------------------------------------------------------
class BottleneckCrossAttn(nn.Module):
    def __init__(self, feat_ch, sh_dim=4, d_model=256, n_heads=8, dropout=0.1):
        super().__init__()
        self.q_proj = nn.Conv2d(feat_ch, d_model, 1)
        self.kv_proj = nn.Sequential(
            nn.Conv2d(sh_dim, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, d_model, 3, stride=2, padding=1),
            nn.BatchNorm2d(d_model), nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4), nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Conv2d(d_model, feat_ch, 1)

    def forward(self, feat, energy_map):
        B, C, Hb, Wb = feat.shape
        q = self.q_proj(feat)
        q_tokens = q.flatten(2).transpose(1, 2)
        kv = self.kv_proj(energy_map)
        kv_tokens = kv.flatten(2).transpose(1, 2)
        attn_out, _ = self.attn(q_tokens, kv_tokens, kv_tokens, need_weights=False)
        x = q_tokens + attn_out
        x = x + self.ffn(x)
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(B, -1, Hb, Wb)
        return feat + self.out_proj(x)


# ----------------------------------------------------------------
# SH Coefficient Head: bottleneck features -> [B, n_sh]
# ----------------------------------------------------------------
class SHCoeffHead(nn.Module):
    def __init__(self, feat_ch, n_sh=4, hidden=128):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(feat_ch, hidden),
            nn.GELU(),
            nn.Linear(hidden, n_sh),
        )

    def forward(self, feat):
        return self.fc(self.pool(feat).flatten(1))  # [B, n_sh]


# ----------------------------------------------------------------
# Single Branch: UNet + SH prediction + energy map fusion
# ----------------------------------------------------------------
class SHBranchNet(nn.Module):
    """
    input -> UNet encoder -> bottleneck
      -> SH coeff head -> energy map (coeffs * SH basis)
      -> cross-attn fuse energy map with bottleneck
      -> UNet decoder -> depth
    """
    def __init__(self, cfg, input_nc, output_nc=1, base_ch=64,
                 n_sh=4, d_model=256, n_heads=8, dropout=0.0):
        super().__init__()
        self.cfg = cfg

        # Encoder
        self.in_conv = ConvBlock(input_nc, base_ch)
        self.down1 = Down(base_ch, base_ch * 2)
        self.down2 = Down(base_ch * 2, base_ch * 4)
        self.down3 = Down(base_ch * 4, base_ch * 8)
        self.down4 = Down(base_ch * 8, base_ch * 8)

        # Bottleneck
        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 8)

        # SH coefficient prediction
        self.sh_head = SHCoeffHead(base_ch * 8, n_sh=n_sh)

        # Cross-attention fusion
        self.fusion = BottleneckCrossAttn(
            feat_ch=base_ch * 8, sh_dim=n_sh,
            d_model=d_model, n_heads=n_heads, dropout=0.1,
        )
        self.fusion_scale = nn.Parameter(torch.tensor(0.0))

        # Decoder
        self.up4 = Up(base_ch * 8, base_ch * 8, base_ch * 8, dropout=dropout)
        self.up3 = Up(base_ch * 8, base_ch * 4, base_ch * 4)
        self.up2 = Up(base_ch * 4, base_ch * 2, base_ch * 2)
        self.up1 = Up(base_ch * 2, base_ch, base_ch)
        self.out_conv = nn.Conv2d(base_ch, output_nc, 1)

    def forward(self, x, sh_basis, return_aux=False):
        """
        x:        [B, C_in, H, W]
        sh_basis: [n_sh, H, W]   (buffer, same device)
        """
        # Encoder
        x0 = self.in_conv(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)
        b = self.bottleneck(x4)

        # SH coefficients from bottleneck
        sh_coeffs = self.sh_head(b)  # [B, n_sh]

        # Energy map: coeffs * basis
        energy_map = sh_coeffs[:, :, None, None] * sh_basis[None]  # [B, n_sh, H, W]

        # Fuse energy map into bottleneck
        fused = self.fusion(b, energy_map)
        b = b + self.fusion_scale.tanh() * (fused - b)

        # Decoder
        y3 = self.up4(b, x3)
        y2 = self.up3(y3, x2)
        y1 = self.up2(y2, x1)
        y0 = self.up1(y1, x0)
        out = self.out_conv(y0)

        if getattr(self.cfg.dataset, "depth_norm", False):
            out = torch.sigmoid(out)
        else:
            out = F.relu(out)

        if return_aux:
            return out, {"sh_coeffs": sh_coeffs, "energy_map": energy_map}
        return out


# ----------------------------------------------------------------
# KD Framework: wraps audio + visual branches
# ----------------------------------------------------------------
class SHDistillFramework(nn.Module):
    def __init__(self, cfg, base_ch=64, n_sh=4, d_model=256, n_heads=8,
                 H_erp=256, W_erp=512, dropout=0.0):
        super().__init__()
        self.audio_net = SHBranchNet(
            cfg, input_nc=2, base_ch=base_ch,
            n_sh=n_sh, d_model=d_model, n_heads=n_heads, dropout=dropout,
        )
        self.visual_net = SHBranchNet(
            cfg, input_nc=3, base_ch=base_ch,
            n_sh=n_sh, d_model=d_model, n_heads=n_heads, dropout=dropout,
        )
        basis = sh1_basis_erp(H_erp, W_erp)
        self.register_buffer("sh_basis", basis, persistent=False)  # [4, H, W]

    def forward(self, spec, rgb, return_aux=False):
        """
        spec: [B, 2, H, W]  binaural spectrogram
        rgb:  [B, 3, H, W]  ERP RGB image
        returns: depth_a, depth_v (, aux_a, aux_v)
        """
        if return_aux:
            depth_a, aux_a = self.audio_net(spec, self.sh_basis, return_aux=True)
            depth_v, aux_v = self.visual_net(rgb, self.sh_basis, return_aux=True)
            return depth_a, depth_v, aux_a, aux_v
        depth_a = self.audio_net(spec, self.sh_basis)
        depth_v = self.visual_net(rgb, self.sh_basis)
        return depth_a, depth_v
