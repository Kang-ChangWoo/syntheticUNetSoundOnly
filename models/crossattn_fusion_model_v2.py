import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Basic blocks (same as yours)
# -------------------------
class ConvBlock(nn.Module):
    """(Conv -> BN -> LeakyReLU) x2"""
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
    """Downsample by 2 then conv-block"""
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 4, stride=2, padding=1, bias=not norm)
        self.norm = nn.BatchNorm2d(out_ch) if norm else nn.Identity()
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv = ConvBlock(out_ch, out_ch, norm=norm)

    def forward(self, x):
        x = self.act(self.norm(self.down(x)))
        x = self.conv(x)
        return x


class Up(nn.Module):
    """Upsample by 2, concat skip, then conv-block"""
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
        x = self.conv(x)
        return x


# -------------------------
# (1) energy_map log+normalize
# -------------------------
class EnergyPreNorm(nn.Module):
    """
    Stabilize FOA energy maps:
      - log1p for dynamic range
      - per-sample, per-channel standardization
    """
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, e):
        # e: [B, sh_dim, H, W] (assume non-negative; if not, clamp)
        e = torch.clamp(e, min=0.0)
        e = torch.log1p(e)  # dynamic range compression

        # per-sample per-channel normalize
        mean = e.mean(dim=(2, 3), keepdim=True)
        var = e.var(dim=(2, 3), keepdim=True, unbiased=False)
        e = (e - mean) / torch.sqrt(var + self.eps)
        return e


# -------------------------
# (2) Mid-scale FiLM injection
# -------------------------
class FiLM2D(nn.Module):
    """
    Feature-wise linear modulation: y = x * (1 + tanh(gamma)) + beta
    gamma, beta are predicted from conditioning map (energy) resized to x's spatial size.
    """
    def __init__(self, feat_ch, cond_ch, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cond_ch, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, feat_ch * 2, 1),
        )
        # start near identity
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, cond):
        """
        x:    [B, C, Hx, Wx]
        cond: [B, cond_ch, Hc, Wc]  (will be resized)
        """
        if cond.shape[-2:] != x.shape[-2:]:
            cond = F.interpolate(cond, size=x.shape[-2:], mode="bilinear", align_corners=False)

        gb = self.net(cond)  # [B, 2C, Hx, Wx]
        gamma, beta = torch.chunk(gb, 2, dim=1)

        # stable modulation (identity at init)
        x = x * (1.0 + torch.tanh(gamma)) + beta
        return x


# -------------------------
# Bottleneck cross-attention (keep yours)
# -------------------------
class BottleneckCrossAttn(nn.Module):
    def __init__(self, feat_ch, sh_dim=4, d_model=256, n_heads=8, dropout=0.1):
        super().__init__()
        self.q_proj = nn.Conv2d(feat_ch, d_model, 1)
        self.kv_proj = nn.Sequential(
            nn.Conv2d(sh_dim, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, d_model, 3, stride=2, padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
        )
        self.norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Conv2d(d_model, feat_ch, 1)

    def forward(self, feat, energy_map):
        B, C, Hb, Wb = feat.shape
        q = self.q_proj(feat)
        q_tokens = q.flatten(2).transpose(1, 2)  # [B, Nq, D]

        kv = self.kv_proj(energy_map)
        kv_tokens = kv.flatten(2).transpose(1, 2)  # [B, Nk, D]

        attn_out, _ = self.attn(q_tokens, kv_tokens, kv_tokens, need_weights=False)
        x = q_tokens + attn_out
        x = x + self.ffn(x)
        x = self.norm(x)

        x = x.transpose(1, 2).reshape(B, -1, Hb, Wb)
        fused = feat + self.out_proj(x)
        return fused


# -------------------------
# Cross-attn + Mid-scale FiLM Fusion UNet (V2.1)
#   - energy log+norm
#   - FiLM at mid-scales (x1/x2/x3)
#   - keep bottleneck cross-attn
# -------------------------
class CrossAttnFusionUNetV21(nn.Module):
    """
    spec:       [B, 2, H, W] binaural spectrogram
    energy_map: [B, 4, H, W] FOA energy maps (ERP)
    """
    def __init__(
        self,
        cfg,
        input_nc=2,
        output_nc=1,
        base_ch=64,
        sh_dim=4,
        d_model=256,
        n_heads=8,
        dropout=0.0,
        film_hidden=64,
    ):
        super().__init__()
        self.cfg = cfg

        # energy pre-norm (log + per-sample norm)
        self.energy_norm = EnergyPreNorm(eps=1e-6)

        # Encoder
        self.in_conv = ConvBlock(input_nc, base_ch, norm=True)     # H, W
        self.down1 = Down(base_ch, base_ch * 2, norm=True)         # H/2
        self.down2 = Down(base_ch * 2, base_ch * 4, norm=True)     # H/4
        self.down3 = Down(base_ch * 4, base_ch * 8, norm=True)     # H/8
        self.down4 = Down(base_ch * 8, base_ch * 8, norm=True)     # H/16

        # Mid-scale FiLM (inject into encoder skips)
        self.film1 = FiLM2D(feat_ch=base_ch * 2, cond_ch=sh_dim, hidden=film_hidden)  # x1
        self.film2 = FiLM2D(feat_ch=base_ch * 4, cond_ch=sh_dim, hidden=film_hidden)  # x2
        self.film3 = FiLM2D(feat_ch=base_ch * 8, cond_ch=sh_dim, hidden=film_hidden)  # x3

        # Bottleneck conv + cross-attn fusion
        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 8, norm=True)
        self.fusion = BottleneckCrossAttn(
            feat_ch=base_ch * 8,
            sh_dim=sh_dim,
            d_model=d_model,
            n_heads=n_heads,
            dropout=0.1,
        )
        self.fusion_scale = nn.Parameter(torch.tensor(0.0))  # 안정적 blending

        # Decoder
        self.up4 = Up(base_ch * 8, base_ch * 8, base_ch * 8, norm=True, dropout=dropout)  # -> H/8
        self.up3 = Up(base_ch * 8, base_ch * 4, base_ch * 4, norm=True, dropout=0.0)     # -> H/4
        self.up2 = Up(base_ch * 4, base_ch * 2, base_ch * 2, norm=True, dropout=0.0)     # -> H/2
        self.up1 = Up(base_ch * 2, base_ch,     base_ch,     norm=True, dropout=0.0)     # -> H

        self.out_conv = nn.Conv2d(base_ch, output_nc, kernel_size=1)

    def forward(self, spec, energy_map):
        # (1) normalize conditioning first
        e = self.energy_norm(energy_map)

        # Encoder with skips
        x0 = self.in_conv(spec)     # [B, C, H, W]
        x1 = self.down1(x0)         # [B, 2C, H/2, W/2]
        x2 = self.down2(x1)         # [B, 4C, H/4, W/4]
        x3 = self.down3(x2)         # [B, 8C, H/8, W/8]
        x4 = self.down4(x3)         # [B, 8C, H/16, W/16]

        # (2) mid-scale FiLM injection (use normalized energy)
        x1 = self.film1(x1, e)
        x2 = self.film2(x2, e)
        x3 = self.film3(x3, e)

        # Bottleneck + cross-attn fusion
        b = self.bottleneck(x4)
        fused = self.fusion(b, e)
        b = b + self.fusion_scale.tanh() * (fused - b)

        # Decoder
        y3 = self.up4(b, x3)
        y2 = self.up3(y3, x2)
        y1 = self.up2(y2, x1)
        y0 = self.up1(y1, x0)

        out = self.out_conv(y0)

        # Output activation (keep your V1 logic)
        if getattr(self.cfg.dataset, "depth_norm", False):
            out = torch.sigmoid(out)
        else:
            out = F.relu(out)

        return out


# Alias
CrossAttnFusionUNet = CrossAttnFusionUNetV21