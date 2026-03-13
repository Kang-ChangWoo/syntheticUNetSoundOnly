import torch
import torch.nn as nn
import torch.nn.functional as F
import functools


class UnetSkipConnectionBlock(nn.Module):

    def __init__(self, cfg, outer_nc, inner_nc, input_nc=None,
                 submodule=None, outermost=False, innermost=False,
                 norm_layer=nn.BatchNorm2d, use_dropout=False):
        super().__init__()
        self.outermost = outermost

        use_bias = (type(norm_layer) == functools.partial and norm_layer.func == nn.InstanceNorm2d) or norm_layer == nn.InstanceNorm2d
        if input_nc is None:
            input_nc = outer_nc

        downconv = nn.Conv2d(input_nc, inner_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
        downrelu = nn.LeakyReLU(0.2, True)
        downnorm = norm_layer(inner_nc)
        uprelu = nn.ReLU(True)
        upnorm = norm_layer(outer_nc)

        if outermost:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1)
            down = [downconv]
            up = [uprelu, upconv, nn.Sigmoid() if cfg.dataset.depth_norm else nn.ReLU()]
            model = down + [submodule] + up
        elif innermost:
            upconv = nn.ConvTranspose2d(inner_nc, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv]
            up = [uprelu, upconv, upnorm]
            model = down + up
        else:
            upconv = nn.ConvTranspose2d(inner_nc * 2, outer_nc, kernel_size=4, stride=2, padding=1, bias=use_bias)
            down = [downrelu, downconv, downnorm]
            up = [uprelu, upconv, upnorm]
            if use_dropout:
                model = down + [submodule] + up + [nn.Dropout(0.5)]
            else:
                model = down + [submodule] + up

        self.model = nn.Sequential(*model)

    def forward(self, x):
        if self.outermost:
            return self.model(x)
        else:
            return torch.cat([x, self.model(x)], 1)


class FiLMFusionUNet(nn.Module):
    """UNet with FiLM modulation from FOA ambisonic energy map.

    The UNet processes the binaural spectrogram. A CNN encoder extracts
    features from the SH-reconstructed energy map (ERP format, 1ch).
    FiLM parameters (gamma, beta) modulate the UNet output.
    """

    def __init__(self, cfg, input_nc=2, output_nc=1, num_downs=8, ngf=64,
                 sh_dim=4, d_model=256, use_dropout=False):
        super().__init__()
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)

        # Build UNet (same as baseline)
        unet_block = UnetSkipConnectionBlock(cfg, ngf * 8, ngf * 8, submodule=None, norm_layer=norm_layer, innermost=True)
        for _ in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(cfg, ngf * 8, ngf * 8, submodule=unet_block, norm_layer=norm_layer, use_dropout=use_dropout)
        unet_block = UnetSkipConnectionBlock(cfg, ngf * 4, ngf * 8, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(cfg, ngf * 2, ngf * 4, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(cfg, ngf, ngf * 2, submodule=unet_block, norm_layer=norm_layer)
        self.unet = UnetSkipConnectionBlock(cfg, output_nc, ngf, input_nc=input_nc, submodule=unet_block, outermost=True, norm_layer=norm_layer)

        # Energy map encoder: CNN to extract spatial features from (4, H, W) per-SH-component ERP maps
        self.energy_enc = nn.Sequential(
            nn.Conv2d(sh_dim, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, d_model, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(d_model),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

        # FiLM: gamma, beta for modulating UNet output
        self.film_norm = nn.BatchNorm2d(output_nc)
        self.to_gamma_beta = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, output_nc * 2),
        )

    def forward(self, spec, energy_map):
        """
        spec: [B, 2, H, W] binaural spectrogram
        energy_map: [B, 4, H, W] per-SH-component energy maps (ERP format)
        """
        unet_out = self.unet(spec)  # [B, 1, H, W]

        # Encode energy map -> global feature
        feat = self.energy_enc(energy_map).flatten(1)  # [B, d_model]

        # FiLM modulation
        gamma_beta = self.to_gamma_beta(feat)  # [B, 2*output_nc]
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1)  # [B, 1, 1, 1]
        beta = beta.unsqueeze(-1).unsqueeze(-1)

        out = self.film_norm(unet_out)
        out = (1 + gamma) * out + beta
        out = torch.sigmoid(out)

        return out
