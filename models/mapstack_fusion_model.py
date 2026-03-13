import torch
import torch.nn as nn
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


class MapStackFusionUNet(nn.Module):
    """UNet with channel-stacked ambisonic energy map (early fusion).

    The per-SH-component energy maps (4 channels, ERP format) are concatenated
    with the binaural spectrogram (2 channels), creating a 6-channel input
    to the UNet. Each channel encodes one SH basis pattern (Y_0^0, Y_1^{-1},
    Y_1^0, Y_1^1) weighted by its RMS energy.
    """

    def __init__(self, cfg, input_nc=2, output_nc=1, num_downs=8, ngf=64,
                 sh_dim=4, use_dropout=False):
        super().__init__()
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)

        # Total input channels = binaural (2) + energy map (1) = 3
        total_input_nc = input_nc + sh_dim

        # Build UNet with expanded input channels
        unet_block = UnetSkipConnectionBlock(cfg, ngf * 8, ngf * 8, submodule=None, norm_layer=norm_layer, innermost=True)
        for _ in range(num_downs - 5):
            unet_block = UnetSkipConnectionBlock(cfg, ngf * 8, ngf * 8, submodule=unet_block, norm_layer=norm_layer, use_dropout=use_dropout)
        unet_block = UnetSkipConnectionBlock(cfg, ngf * 4, ngf * 8, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(cfg, ngf * 2, ngf * 4, submodule=unet_block, norm_layer=norm_layer)
        unet_block = UnetSkipConnectionBlock(cfg, ngf, ngf * 2, submodule=unet_block, norm_layer=norm_layer)
        self.unet = UnetSkipConnectionBlock(cfg, output_nc, ngf, input_nc=total_input_nc, submodule=unet_block, outermost=True, norm_layer=norm_layer)

    def forward(self, spec, energy_map):
        """
        spec: [B, 2, H, W] binaural spectrogram
        energy_map: [B, 4, H, W] per-SH-component energy maps (ERP format)
        """
        x = torch.cat([spec, energy_map], dim=1)  # [B, 3, H, W]
        return self.unet(x)
