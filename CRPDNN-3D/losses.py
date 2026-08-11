import torch


def tv_charbonnier_abs_3d(reChi, imChi, eps=1e-6):
    chi_abs = torch.sqrt(reChi**2 + imChi**2 + eps)

    dx = chi_abs[1:, :-1, :-1] - chi_abs[:-1, :-1, :-1]
    dy = chi_abs[:-1, 1:, :-1] - chi_abs[:-1, :-1, :-1]
    dz = chi_abs[:-1, :-1, 1:] - chi_abs[:-1, :-1, :-1]

    return torch.sqrt(dx**2 + dy**2 + dz**2 + eps).mean()
