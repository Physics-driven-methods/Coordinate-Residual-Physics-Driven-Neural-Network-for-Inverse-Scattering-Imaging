import torch


def bicgstab_torch(Afun, b, tol, max_iter, x0=None):
    b = b.reshape(-1)

    if x0 is None:
        x = torch.zeros_like(b)
    else:
        x = x0.reshape(-1).clone()

    r = b - Afun(x)
    r_hat = r.clone()

    normb = torch.linalg.norm(b)
    if normb == 0:
        return x, 0, 0.0, 0

    rho_old = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    alpha = torch.tensor(1.0, dtype=b.dtype, device=b.device)
    omega = torch.tensor(1.0, dtype=b.dtype, device=b.device)

    v = torch.zeros_like(b)
    p = torch.zeros_like(b)

    relres = (torch.linalg.norm(r) / normb).item()
    if relres < tol:
        return x, 0, relres, 0

    flag = 1
    iters = 0

    for k in range(1, max_iter + 1):
        rho_new = torch.dot(torch.conj(r_hat), r)
        if torch.abs(rho_new) < 1e-30:
            break

        if k == 1:
            p = r.clone()
        else:
            beta = (rho_new / rho_old) * (alpha / omega)
            p = r + beta * (p - omega * v)

        v = Afun(p)
        denom = torch.dot(torch.conj(r_hat), v)
        if torch.abs(denom) < 1e-30:
            break

        alpha = rho_new / denom
        s = r - alpha * v

        relres_s = (torch.linalg.norm(s) / normb).item()
        if relres_s < tol:
            x = x + alpha * p
            relres = relres_s
            flag = 0
            iters = k
            break

        t = Afun(s)
        tt = torch.dot(torch.conj(t), t)
        if torch.abs(tt) < 1e-30:
            break

        omega = torch.dot(torch.conj(t), s) / tt
        x = x + alpha * p + omega * s
        r = s - omega * t

        relres = (torch.linalg.norm(r) / normb).item()
        iters = k

        if relres < tol:
            flag = 0
            break

        if torch.abs(omega) < 1e-30:
            break

        rho_old = rho_new

    return x, flag, relres, iters


def apply_forward_vie_fft_torch(x, chi, kernels, M):
    Nvox = M ** 3

    E = x.reshape(3, M, M, M).permute(3, 2, 1, 0).contiguous()

    P1 = chi * E[:, :, :, 0]
    P2 = chi * E[:, :, :, 1]
    P3 = chi * E[:, :, :, 2]

    Ppad = kernels["P"]

    Phat1 = torch.fft.fftn(P1, s=(Ppad, Ppad, Ppad))
    Phat2 = torch.fft.fftn(P2, s=(Ppad, Ppad, Ppad))
    Phat3 = torch.fft.fftn(P3, s=(Ppad, Ppad, Ppad))

    fftK = kernels["fftK"]

    GEhat1 = fftK[0][0] * Phat1 + fftK[0][1] * Phat2 + fftK[0][2] * Phat3
    GEhat2 = fftK[1][0] * Phat1 + fftK[1][1] * Phat2 + fftK[1][2] * Phat3
    GEhat3 = fftK[2][0] * Phat1 + fftK[2][1] * Phat2 + fftK[2][2] * Phat3

    GE1_full = torch.fft.ifftn(GEhat1)
    GE2_full = torch.fft.ifftn(GEhat2)
    GE3_full = torch.fft.ifftn(GEhat3)

    cs = int(kernels["cropStart"])
    ce = int(kernels["cropEnd"])

    GE1 = GE1_full[cs - 1:ce, cs - 1:ce, cs - 1:ce]
    GE2 = GE2_full[cs - 1:ce, cs - 1:ce, cs - 1:ce]
    GE3 = GE3_full[cs - 1:ce, cs - 1:ce, cs - 1:ce]

    Y = torch.zeros((M, M, M, 3), dtype=x.dtype, device=x.device)

    Y[:, :, :, 0] = (1 + chi / 3) * E[:, :, :, 0] - GE1
    Y[:, :, :, 1] = (1 + chi / 3) * E[:, :, :, 1] - GE2
    Y[:, :, :, 2] = (1 + chi / 3) * E[:, :, :, 2] - GE3

    y = Y.permute(3, 2, 1, 0).contiguous().reshape(3 * Nvox)

    return y


def compute_scattered_data_for_all_sources_torch(chi, EincGrid, kernels, rxCpl, M, tolFwd, maxFwdIter, x0_list=None):
    Ni = EincGrid.shape[4]
    Ns = rxCpl["Gx"].shape[0]
    Nvox = M**3

    Kpred = torch.zeros((Ns, Ni), dtype=EincGrid.dtype, device=EincGrid.device)

    if x0_list is None:
        x0_list = [None] * Ni

    x0_new = [None] * Ni

    # 与电场向量保持相同的体素排列顺序
    chi_vec = chi.permute(2, 1, 0).contiguous().reshape(-1, 1)

    def Afun(x):
        return apply_forward_vie_fft_torch(x, chi, kernels, M)

    for isrc in range(Ni):
        rhs = (EincGrid[:, :, :, :, isrc].permute(3, 2, 1, 0).contiguous().reshape(3 * Nvox))

        Evec, flag, relres, iters = bicgstab_torch(Afun, rhs, tolFwd, maxFwdIter, x0=x0_list[isrc])

        x0_new[isrc] = Evec.detach()

        if flag != 0:
            print(
                f"Forward bicgstab source {isrc + 1}: "
                f"flag={flag}, relres={relres:.3e}, iter={iters}"
            )

        E = Evec.reshape(3, Nvox).transpose(0, 1).contiguous()
        polarization = chi_vec * E

        Kpred[:, isrc] = (rxCpl["Gx"] @ polarization[:, 0] + rxCpl["Gy"] @ polarization[:, 1] + rxCpl["Gz"] @ polarization[:, 2])

    return Kpred, x0_new
