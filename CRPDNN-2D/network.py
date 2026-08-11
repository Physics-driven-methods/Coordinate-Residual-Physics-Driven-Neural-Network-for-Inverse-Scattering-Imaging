import numpy as np
import torch
import torch.nn as nn

from config import GRID_SIZE, device
from losses import tv_charbonnier_abs_2d
from physics import compute_sca


def make_coord_features_2d(grid_size, coord_device):
    grid = torch.linspace(-1.0, 1.0, grid_size, device=coord_device)
    x, y = torch.meshgrid(grid, grid, indexing="ij")
    r2 = x**2 + y**2

    features = [
        x,
        y,
        r2,
        torch.sin(np.pi * x),
        torch.cos(np.pi * x),
        torch.sin(np.pi * y),
        torch.cos(np.pi * y),
        torch.sin(2 * np.pi * x),
        torch.cos(2 * np.pi * x),
        torch.sin(2 * np.pi * y),
        torch.cos(2 * np.pi * y),
    ]

    return torch.stack(features, dim=0).unsqueeze(0)


class ResBlock2D(nn.Module):
    def __init__(self, channels, dilation=1, res_scale=0.1):
        super().__init__()
        self.res_scale = res_scale

        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )

        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=dilation,
            dilation=dilation,
        )

        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        residual = self.act(self.conv1(x))
        residual = self.conv2(residual)
        return x + self.res_scale * residual


class CoordResidualPDNN2D(nn.Module):
    def __init__(self, grid_size=GRID_SIZE, width=48):
        super().__init__()

        self.grid_size = grid_size
        self.call_count = 0

        self.warmup_epochs = 30
        self.rho_tv = 0.02
        self.rho_bound = 0.05
        self.eps_reg = 1e-8
        self.bound_tol = 1e-8
        self.last_lambda_tv = 0.0
        self.last_lambda_bound = 0.0

        coord_features = make_coord_features_2d(
            grid_size,
            coord_device=torch.device("cpu"),
        )

        self.register_buffer("coord_features", coord_features)

        in_channels = 2 + coord_features.shape[1]
        self.stem = nn.Conv2d(
            in_channels,
            width,
            kernel_size=3,
            padding=1,
        )

        dilations = [1, 1, 2, 2, 4, 4, 8, 4, 2, 1]

        self.blocks = nn.Sequential(
            *[
                ResBlock2D(
                    width,
                    dilation=dilation,
                    res_scale=0.1,
                )
                for dilation in dilations
            ]
        )

        self.head = nn.Sequential(
            nn.SiLU(inplace=True),
            nn.Conv2d(
                width,
                width // 2,
                kernel_size=3,
                padding=1,
            ),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                width // 2,
                2,
                kernel_size=1,
            ),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="linear")

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def make_zero_input(self, batch_size=1):
        return torch.zeros(
            batch_size,
            2,
            self.grid_size,
            self.grid_size,
            dtype=torch.float32,
            device=device,
        )

    def forward(self, chi_init):
        batch_size = chi_init.shape[0]
        coord = self.coord_features.expand(batch_size, -1, -1, -1)

        x = torch.cat([chi_init, coord], dim=1)
        hidden = self.stem(x)
        hidden = self.blocks(hidden)
        residual = self.head(hidden)

        return chi_init + residual

    def loss(self, batch_label):
        if batch_label.shape[0] != 1:
            raise ValueError(
                "The current full-wave solver supports batch_size=1 only."
            )

        pre_chi = self.forward(self.make_zero_input())

        pre_chi_vector = (pre_chi[0, 0].T.reshape(-1) + 1j * pre_chi[0, 1].T.reshape(-1))

        predicted_sca = compute_sca(pre_chi_vector)

        measured_sca = (batch_label[0, 0].to(device) + 1j * batch_label[0, 1].to(device))

        residual = predicted_sca - measured_sca

        loss_data = torch.sum(torch.abs(residual) ** 2) / (torch.sum(torch.abs(measured_sca) ** 2) + 1e-12)

        re_chi = pre_chi[:, 0]
        im_chi = pre_chi[:, 1]

        penalty_real = torch.relu(-re_chi).mean()
        loss_tv = tv_charbonnier_abs_2d(re_chi, im_chi)

        if self.call_count < self.warmup_epochs:
            lambda_tv = torch.zeros((), dtype=torch.float32, device=device)

            lambda_bound = torch.zeros((), dtype=torch.float32, device=device)
        else:
            loss_data_ref = loss_data.detach()

            lambda_tv = self.rho_tv * loss_data_ref / (loss_tv.detach() + self.eps_reg)

            if penalty_real.detach().item() > self.bound_tol:
                lambda_bound = self.rho_bound * loss_data_ref / (penalty_real.detach() + self.eps_reg)
            else:
                lambda_bound = torch.zeros((), dtype=torch.float32, device=device)

        loss = loss_data + lambda_tv * loss_tv + lambda_bound * penalty_real

        self.last_lambda_tv = float(lambda_tv.detach().cpu())
        self.last_lambda_bound = float(lambda_bound.detach().cpu())
        self.call_count += 1

        return loss
