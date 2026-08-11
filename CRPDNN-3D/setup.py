import torch
import numpy as np
import random
from readPara import *


def set_seed(seed=12):
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # 尽量保证 CUDA 卷积确定性
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
cdtype = torch.complex64

set_seed(12)

EincGrid = torch.as_tensor(incData[fi], dtype=cdtype, device=device) \
    .permute(4, 3, 2, 1, 0).contiguous()  # -> (M,M,M,3,Ni)

Kmeas = torch.as_tensor(measData[fi], dtype=cdtype, device=device) \
    .transpose(0, 1).contiguous()  # -> (Ns,Ni)

rxCpl = {
    "Gx": torch.as_tensor(rxCouplingDB[fi]["Gx"], dtype=cdtype, device=device).transpose(0, 1).contiguous(),
    "Gy": torch.as_tensor(rxCouplingDB[fi]["Gy"], dtype=cdtype, device=device).transpose(0, 1).contiguous(),
    "Gz": torch.as_tensor(rxCouplingDB[fi]["Gz"], dtype=cdtype, device=device).transpose(0, 1).contiguous(),
}

kernels = {
    "P": int(kernelDB[fi]["P"]),
    "cropStart": int(kernelDB[fi]["cropStart"]),
    "cropEnd": int(kernelDB[fi]["cropEnd"]),
    "fftK": [
        [
            torch.as_tensor(kernelDB[fi]["fftK"][i][j], dtype=cdtype, device=device).permute(2, 1, 0).contiguous()
            for j in range(3)
        ]
        for i in range(3)
    ],
}
