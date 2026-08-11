import torch
import torch.nn as nn
import numpy as np


class ResBlock3D(nn.Module):
    def __init__(self, channels, dilation=1, res_scale=0.1):
        super().__init__()
        self.res_scale = res_scale

        self.conv1 = nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=True)
        self.conv2 = nn.Conv3d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=True)

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        y = self.act(self.conv1(x))
        y = self.conv2(y)
        return x + self.res_scale * y


class ContrastResNet3D(nn.Module):
    def __init__(self, in_channels, width=48):
        super().__init__()

        self.stem = nn.Conv3d(in_channels, width, kernel_size=3, padding=1)

        dilations = [1, 1, 2, 2, 4, 4, 8, 4, 2, 1]

        self.blocks = nn.Sequential(
            *[ResBlock3D(width, dilation=d, res_scale=0.1) for d in dilations]
        )

        self.head = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv3d(width, width // 2, kernel_size=3, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv3d(width // 2, 2, kernel_size=1)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # 最后一层初始化为 0
        last = self.head[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, x):

        chi_init = x[:, 0:2]

        h = self.stem(x)
        h = self.blocks(h)

        residual = self.head(h)

        chi_out = chi_init + residual

        return chi_out


def make_coord_features(M, device):

    grid = torch.linspace(-1.0, 1.0, M, device=device)
    x, y, z = torch.meshgrid(grid, grid, grid, indexing='ij')

    r2 = x**2 + y**2 + z**2

    feats = [
        x, y, z, r2,
        torch.sin(np.pi * x), torch.cos(np.pi * x),
        torch.sin(np.pi * y), torch.cos(np.pi * y),
        torch.sin(np.pi * z), torch.cos(np.pi * z),
        torch.sin(2 * np.pi * x), torch.cos(2 * np.pi * x),
        torch.sin(2 * np.pi * y), torch.cos(2 * np.pi * y),
        torch.sin(2 * np.pi * z), torch.cos(2 * np.pi * z),
    ]

    coord = torch.stack(feats, dim=0).unsqueeze(0)

    return coord
