import torch


def tv_charbonnier_abs_2d(re_chi, im_chi, eps=1e-6):
    chi_abs = torch.sqrt(re_chi**2 + im_chi**2 + eps)

    dx = chi_abs[..., 1:, :-1] - chi_abs[..., :-1, :-1]
    dy = chi_abs[..., :-1, 1:] - chi_abs[..., :-1, :-1]
    tv_map = torch.sqrt(dx**2 + dy**2 + eps)

    return tv_map.mean()
