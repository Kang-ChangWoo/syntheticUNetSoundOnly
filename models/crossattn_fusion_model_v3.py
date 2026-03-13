import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# SH basis (order=1) builder
# -------------------------
def sh1_basis_erp(H: int, W: int, device=None, dtype=torch.float32):
    """
    Real SH basis (l<=1) on ERP grid.
    Returns basis: [4, H, W] corresponding to [Y00, Y1-1, Y10, Y11] (one common real basis convention).
    Note: scale factors are not critical if you use cosine-direction loss on coeffs.
    """
    # ERP: u in [-pi, pi), v in [0, pi]
    # theta: polar angle [0, pi], phi: azimuth [-pi, pi)
    ys = torch.linspace(0, math.pi, H, device=device, dtype=dtype)          # theta
    xs = torch.linspace(-math.pi, math.pi, W, device=device, dtype=dtype)   # phi
    theta, phi = torch.meshgrid(ys, xs, indexing="ij")

    # Real SH (up to constant factors)
    # Y00 ~ 1
    Y00 = torch.ones_like(theta)

    # For real SH:
    # Y1-1 ~ sin(theta)*sin(phi)
    # Y10  ~ cos(theta)
    # Y11  ~ sin(theta)*cos(phi)
    Y1m1 = torch.sin(theta) * torch.sin(phi)
    Y10  = torch.cos(theta)
    Y11  = torch.sin(theta) * torch.cos(phi)

    basis = torch.stack([Y00, Y1m1, Y10, Y11], dim=0)  # [4,H,W]
    return basis


# -------------------------
# FOA -> SH1 coefficients head
# -------------------------
class FOAtoSH1Coeff(nn.Module):
    """
    Predict SH1 coeffs from energy_map.
    Returns coeffs: [B, 4] for [c00, c1-1, c10, c11]
    """
    def __init__(self, sh_dim=4, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(sh_dim, hidden, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, 3, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),  # [B, hidden, 1, 1]
        )
        self.fc = nn.Linear(hidden, 4)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, e):
        x = self.net(e).flatten(1)  # [B, hidden]
        c = self.fc(x)              # [B, 4]
        return c


# -------------------------
# Energy preprocessing (추천: log만 + global scale)
# -------------------------
class EnergyPreNorm(nn.Module):
    def __init__(self, eps=1e-6, use_channelwise_std=False):
        super().__init__()
        self.eps = eps
        self.use_channelwise_std = use_channelwise_std

    def forward(self, e):
        e = torch.clamp(e, min=0.0)
        e = torch.log1p(e)

        # global scale normalize (direction pattern 유지)
        e = e / (e.mean(dim=(1,2,3), keepdim=True) + self.eps)

        # (옵션) channel-wise std: 너가 의심한대로 의미를 약화시킬 수 있어서 기본은 False 추천
        if self.use_channelwise_std:
            mean = e.mean(dim=(2,3), keepdim=True)
            var  = e.var(dim=(2,3), keepdim=True, unbiased=False)
            e = (e - mean) / torch.sqrt(var + self.eps)
        return e


# -------------------------
# Your blocks (ConvBlock/Up same)
# -------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm=True):
        super().__init__()
        layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not norm)]
        if norm: layers += [nn.BatchNorm2d(out_ch)]
        layers += [nn.LeakyReLU(0.2, inplace=True)]
        layers += [nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=not norm)]
        if norm: layers += [nn.BatchNorm2d(out_ch)]
        layers += [nn.LeakyReLU(0.2, inplace=True)]
        self.net = nn.Sequential(*layers)

    def forward(self, x): return self.net(x)


class Down(nn.Module):
    """
    stride를 (freq, time)처럼 튜플로 받을 수 있게 변경
    """
    def __init__(self, in_ch, out_ch, norm=True, stride=(2,2)):
        super().__init__()
        self.down = nn.Conv2d(in_ch, out_ch, 4, stride=stride, padding=1, bias=not norm)
        self.norm = nn.BatchNorm2d(out_ch) if norm else nn.Identity()
        self.act = nn.LeakyReLU(0.2, inplace=True)
        self.conv = ConvBlock(out_ch, out_ch, norm=norm)

    def forward(self, x):
        x = self.act(self.norm(self.down(x)))
        x = self.conv(x)
        return x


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
        x = self.conv(x)
        return x


# -------------------------
# Residual UNet + depth_low(FOA) add
# -------------------------
class DepthLowPlusResidualUNet(nn.Module):
    """
    out_depth = depth_low(FOA) + depth_res(spec, FOA-conditioning optional)
    + (선택) coeff direction loss를 학습 코드에서 추가
    """
    def __init__(self, cfg, input_nc=2, output_nc=1, base_ch=64, sh_dim=4,
                 film_hidden=64, H_erp=256, W_erp=512):
        super().__init__()
        self.cfg = cfg
        self.energy_norm = EnergyPreNorm(use_channelwise_std=False)  # 기본 False 추천

        # SH basis buffer (ERP output resolution)
        basis = sh1_basis_erp(H_erp, W_erp, device="cpu")
        self.register_buffer("sh1_basis", basis, persistent=False)  # [4,H,W]

        # FOA -> SH1 coeff head
        self.foa2coeff = FOAtoSH1Coeff(sh_dim=sh_dim, hidden=128)

        # ---- UNet (residual) ----
        self.in_conv = ConvBlock(input_nc, base_ch, norm=True)

        # 중요: "temporal 정보 죽는" 건 보통 첫 conv가 아니라,
        # downsampling stride=2가 time축까지 같이 줄이기 때문인 경우가 많음.
        # 그래서 초반 down은 (2,1)처럼 time을 덜 줄이게 설정 가능.
        self.down1 = Down(base_ch, base_ch*2, norm=True, stride=(2,1))  # freq↓, time 유지
        self.down2 = Down(base_ch*2, base_ch*4, norm=True, stride=(2,2))
        self.down3 = Down(base_ch*4, base_ch*8, norm=True, stride=(2,2))
        self.down4 = Down(base_ch*8, base_ch*8, norm=True, stride=(2,2))

        self.bottleneck = ConvBlock(base_ch*8, base_ch*8, norm=True)

        self.up4 = Up(base_ch*8, base_ch*8, base_ch*8, norm=True)
        self.up3 = Up(base_ch*8, base_ch*4, base_ch*4, norm=True)
        self.up2 = Up(base_ch*4, base_ch*2, base_ch*2, norm=True)
        self.up1 = Up(base_ch*2, base_ch,   base_ch,   norm=True)

        self.out_conv = nn.Conv2d(base_ch, output_nc, 1)

        # learnable scale for depth_low (안정적으로 시작)
        self.low_scale = nn.Parameter(torch.tensor(0.0))

    def build_depth_low(self, coeff):
        """
        coeff: [B,4]
        returns: depth_low [B,1,H,W]
        """
        # sh1_basis: [4,H,W]
        basis = self.sh1_basis  # buffer on same device automatically
        # [B,4,1,1] * [1,4,H,W] -> [B,4,H,W] sum over 4 -> [B,H,W]
        dlow = (coeff[:, :, None, None] * basis[None, :, :, :]).sum(dim=1, keepdim=True)
        return dlow

    def forward(self, spec, energy_map, return_aux=False):
        e = self.energy_norm(energy_map)

        # depth_low from FOA coeffs
        coeff_foa = self.foa2coeff(e)               # [B,4]
        depth_low = self.build_depth_low(coeff_foa) # [B,1,H,W]
        depth_low = torch.tanh(self.low_scale) * depth_low

        # UNet residual
        x0 = self.in_conv(spec)
        x1 = self.down1(x0)
        x2 = self.down2(x1)
        x3 = self.down3(x2)
        x4 = self.down4(x3)

        b = self.bottleneck(x4)

        y3 = self.up4(b, x3)
        y2 = self.up3(y3, x2)
        y1 = self.up2(y2, x1)
        y0 = self.up1(y1, x0)

        depth_res = self.out_conv(y0)

        # activation (너 로직 유지)
        if getattr(self.cfg.dataset, "depth_norm", False):
            depth_res = torch.sigmoid(depth_res)
        else:
            depth_res = F.relu(depth_res)

        out = depth_low + depth_res

        if return_aux:
            return out, {"coeff_foa": coeff_foa, "depth_low": depth_low}
        return out