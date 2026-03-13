import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Basic blocks
# -------------------------
class ConvBlock(nn.Module):
    """(Conv -> BN -> LeakyReLU) x2"""
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not norm),
        ]
        if norm:
            layers += [nn.BatchNorm2d(out_ch)]
        layers += [nn.LeakyReLU(0.2, inplace=True)]

        layers += [
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=not norm),
        ]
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
        # skip과 spatial size가 1px 정도 어긋날 때 안전하게 맞춤
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.conv(x)
        return x


# -------------------------
# Cross-attention fusion at bottleneck
# -------------------------
class BottleneckCrossAttn(nn.Module):
    """
    Query: bottleneck feature tokens (UNet)
    Key/Value: energy_map tokens
    Output: fused bottleneck feature map (spatial)
    """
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
        """
        feat: [B, C, Hb, Wb] bottleneck features
        energy_map: [B, sh_dim, H, W] energy map (ERP)
        """
        B, C, Hb, Wb = feat.shape

        # Q tokens from bottleneck
        q = self.q_proj(feat)                         # [B, D, Hb, Wb]
        q_tokens = q.flatten(2).transpose(1, 2)       # [B, Nq, D]

        # KV tokens from energy (downsample heavily)
        kv = self.kv_proj(energy_map)                 # [B, D, He, We]
        kv_tokens = kv.flatten(2).transpose(1, 2)     # [B, Nk, D]

        attn_out, _ = self.attn(q_tokens, kv_tokens, kv_tokens, need_weights=False)
        x = q_tokens + attn_out
        x = x + self.ffn(x)
        x = self.norm(x)                               # [B, Nq, D]

        # back to spatial
        x = x.transpose(1, 2).reshape(B, -1, Hb, Wb)   # [B, D, Hb, Wb]
        fused = feat + self.out_proj(x)                # residual fusion
        return fused


# -------------------------
# Cross-attn Fusion UNet (recommended V2)
# -------------------------
class CrossAttnFusionUNetV2(nn.Module):
    """
    spec: [B, 2, H, W] binaural spectrogram
    energy_map: [B, 4, H, W] FOA SH energy maps (ERP)

    Outputs pixel-wise depth: [B, 1, H, W]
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
    ):
        super().__init__()
        self.cfg = cfg

        # Encoder
        self.in_conv = ConvBlock(input_nc, base_ch, norm=True)     # H, W
        self.down1 = Down(base_ch, base_ch * 2, norm=True)         # H/2
        self.down2 = Down(base_ch * 2, base_ch * 4, norm=True)     # H/4
        self.down3 = Down(base_ch * 4, base_ch * 8, norm=True)     # H/8
        self.down4 = Down(base_ch * 8, base_ch * 8, norm=True)     # H/16 (bottleneck in)

        # Bottleneck conv + fusion
        self.bottleneck = ConvBlock(base_ch * 8, base_ch * 8, norm=True)  # Hb, Wb
        self.fusion = BottleneckCrossAttn(
            feat_ch=base_ch * 8,
            sh_dim=sh_dim,
            d_model=d_model,
            n_heads=n_heads,
            dropout=0.1,
        )

        # Decoder
        self.up4 = Up(base_ch * 8, base_ch * 8, base_ch * 8, norm=True, dropout=dropout)  # -> H/8
        self.up3 = Up(base_ch * 8, base_ch * 4, base_ch * 4, norm=True, dropout=0.0)    # -> H/4
        self.up2 = Up(base_ch * 4, base_ch * 2, base_ch * 2, norm=True, dropout=0.0)    # -> H/2
        self.up1 = Up(base_ch * 2, base_ch,     base_ch,     norm=True, dropout=0.0)    # -> H

        self.out_conv = nn.Conv2d(base_ch, output_nc, kernel_size=1)

        # (선택) learnable fusion strength: 처음엔 0 근처로 시작해서 안정화
        self.fusion_scale = nn.Parameter(torch.tensor(0.0))

    def forward(self, spec, energy_map):
        # Encoder with skips
        x0 = self.in_conv(spec)     # [B, C, H, W]
        x1 = self.down1(x0)         # [B, 2C, H/2, W/2]
        x2 = self.down2(x1)         # [B, 4C, H/4, W/4]
        x3 = self.down3(x2)         # [B, 8C, H/8, W/8]
        x4 = self.down4(x3)         # [B, 8C, H/16, W/16]

        b = self.bottleneck(x4)     # [B, 8C, Hb, Wb]

        # Cross-attn fusion at bottleneck (spatial)
        fused = self.fusion(b, energy_map)
        b = b + self.fusion_scale.tanh() * (fused - b)  # 안정적인 blending

        # Decoder
        y3 = self.up4(b, x3)
        y2 = self.up3(y3, x2)
        y1 = self.up2(y2, x1)
        y0 = self.up1(y1, x0)

        out = self.out_conv(y0)

        # Output activation (V1 로직 유지)
        if getattr(self.cfg.dataset, "depth_norm", False):
            out = torch.sigmoid(out)         # [0,1]
        else:
            out = F.relu(out)                # >=0 (필요하면 스케일링은 loss쪽에서)

        return out


# Alias for backward compatibility
CrossAttnFusionUNet = CrossAttnFusionUNetV2