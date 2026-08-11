import h5py
import numpy as np
from types import SimpleNamespace
import math
import scipy.io as sio
import torch


def load_kernelDB_box_as_kernelDB_style(mat_path):
    mat = sio.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    kb = mat["kernelDB_box"]
    if isinstance(kb, np.ndarray) and kb.dtype == object:
        kb = kb.item()

    if hasattr(kb, "fftK"):
        fftK_mat = kb.fftK
        P_mat = kb.P
        cropStart_mat = kb.cropStart
        cropEnd_mat = kb.cropEnd
    elif isinstance(kb, dict):
        fftK_mat = kb["fftK"]
        P_mat = kb["P"]
        cropStart_mat = kb["cropStart"]
        cropEnd_mat = kb["cropEnd"]
    else:
        raise TypeError(f"Unsupported kernelDB_box type: {type(kb)}")

    # fftK: 3x3 nested list
    fftK = [[None for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            fftK[i][j] = np.asarray(fftK_mat[i, j])

    kernels_box = {
        "fftK": fftK,
        "P": np.asarray(P_mat, dtype=int).ravel(),
        "cropStart": np.asarray(cropStart_mat, dtype=int).ravel(),
        "cropEnd": np.asarray(cropEnd_mat, dtype=int).ravel(),
    }

    return kernels_box


def kernelDB_numpy_to_torch(kernels_np, device, cdtype=torch.complex64):
    fftK_torch = [[None for _ in range(3)] for _ in range(3)]
    for i in range(3):
        for j in range(3):
            fftK_torch[i][j] = torch.as_tensor(
                kernels_np["fftK"][i][j],
                dtype=cdtype,
                device=device
            )

    kernels_torch = {
        "fftK": fftK_torch,
        "P": [int(v) for v in np.asarray(kernels_np["P"]).ravel()],
        "cropStart": [int(v) for v in np.asarray(kernels_np["cropStart"]).ravel()],
        "cropEnd": [int(v) for v in np.asarray(kernels_np["cropEnd"]).ravel()],
    }
    return kernels_torch


def _decode_if_needed(x):
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, np.ndarray) and x.dtype.kind == "S":
        return np.array([v.decode("utf-8") for v in x])
    if isinstance(x, np.ndarray) and x.shape == ():
        return x.item()
    return x


def _read_complex_dataset(group, base_path):
    real_path = f"{base_path}_real"
    imag_path = f"{base_path}_imag"

    if real_path not in group or imag_path not in group:
        raise KeyError(f"Missing complex dataset pair: {real_path}, {imag_path}")

    real = group[real_path][()]
    imag = group[imag_path][()]
    return real + 1j * imag


def _read_meta(f):
    meta = {}
    if "meta" not in f:
        return meta

    meta_group = f["meta"]

    for key in meta_group.keys():
        meta[key] = _decode_if_needed(meta_group[key][()])

    for key, value in meta_group.attrs.items():
        meta[key] = _decode_if_needed(value)

    return meta


def _freq_group_name(freq_hz: float) -> str:
    s = f"freq_{freq_hz / 1e9:0.6f}GHz"
    return s.replace(".", "p")


def load_forwardData_hdf5(filename):
    with h5py.File(filename, "r") as f:
        meta = _read_meta(f)

        if "meta" in f and "freqs" in f["meta"]:
            freqs = np.array(f["meta"]["freqs"][()], dtype=float).ravel()
        else:
            freq_groups = [k for k in f.keys() if k.startswith("freq_")]
            freqs = []
            for g in freq_groups:
                s = g[len("freq_"):-len("GHz")].replace("p", ".")
                freqs.append(float(s) * 1e9)
            freqs = np.array(sorted(freqs), dtype=float)

        incData = []
        measData = []
        kernelDB = []
        rxCouplingDB = []
        by_freq = {}

        for freq in freqs:
            grp_name = _freq_group_name(float(freq))
            if grp_name not in f:
                raise KeyError(f"Frequency group '{grp_name}' not found in file.")

            grp = f[grp_name]

            EincGrid = _read_complex_dataset(grp, "EincGrid")

            if "measData_real" in grp and "measData_imag" in grp:
                meas = _read_complex_dataset(grp, "measData")
            else:
                meas = None

            kgrp = grp["kernels"]
            fftK = [[None for _ in range(3)] for _ in range(3)]
            for u in range(1, 4):
                for v in range(1, 4):
                    fftK[u - 1][v - 1] = _read_complex_dataset(kgrp, f"fftK_{u}{v}")

            kernels = {
                "fftK": fftK,
                "P": int(np.array(kgrp["P"][()]).item()),
                "cropStart": int(np.array(kgrp["cropStart"][()]).item()),
                "cropEnd": int(np.array(kgrp["cropEnd"][()]).item()),
            }

            rgrp = grp["rxCpl"]
            rxCpl = {
                "Gx": _read_complex_dataset(rgrp, "Gx"),
                "Gy": _read_complex_dataset(rgrp, "Gy"),
                "Gz": _read_complex_dataset(rgrp, "Gz"),
            }

            incData.append(EincGrid)
            measData.append(meas)
            kernelDB.append(kernels)
            rxCouplingDB.append(rxCpl)

            by_freq[float(freq)] = {
                "EincGrid": EincGrid,
                "measData": meas,
                "kernels": kernels,
                "rxCpl": rxCpl,
            }

    data_dict = {
        "freqs": freqs,
        "incData": incData,
        "measData": measData,
        "kernelDB": kernelDB,
        "rxCouplingDB": rxCouplingDB,
        "meta": meta,
        "by_freq": by_freq,
    }

    data_dict.update(meta)

    return SimpleNamespace(**data_dict)


data = load_forwardData_hdf5("./demo/forward_4GHzdataM32.h5")

freqs = data.freqs
incData = data.incData
kernelDB = data.kernelDB
rxCouplingDB = data.rxCouplingDB
measData = data.measData
meta = data.meta
by_freq = data.by_freq

M = int(data.M)
d = float(data.d)
cellvol = float(data.cellvol)
size_DOI = float(data.size_DOI)
Ni = int(data.Ni)
Ns = int(data.Ns)
freqRef = int(data.freqRef)
srcPolMode = data.srcPolMode
rxPolMode = data.rxPolMode

print("Load Data success！")

channels = 2
c0 = 3e8
fi = 0
freq0 = freqs[fi]
lamda = c0 / freq0
k0 = 2 * math.pi / lamda
maxFwdIter = 120
num_epochs = 300
