import numpy as np
import pandas as pd
import torch

from config import cellrad, device, epsilon0, omega


def read_csv_tensor(path):
    values = pd.read_csv(path, header=None).values
    return torch.tensor(values, dtype=torch.float32, device=device)


inc_field = (read_csv_tensor("./demo/reEiDOI.csv") + 1j * read_csv_tensor("./demo/imEiDOI.csv"))

Gd = (read_csv_tensor("./demo/reGdDOI.csv") + 1j * read_csv_tensor("./demo/imGdDOI.csv"))

Gs = (read_csv_tensor("./demo/reGsDOI.csv") + 1j * read_csv_tensor("./demo/imGsDOI.csv"))


def compute_sca(pre_chi_vector):
    xi_vector = (-1j * omega * epsilon0 * np.pi * cellrad**2 * pre_chi_vector)

    weighted_Gd = Gd * xi_vector.unsqueeze(0)
    weighted_Gs = Gs * xi_vector.unsqueeze(0)

    identity = torch.eye(Gd.shape[0], dtype=Gd.dtype, device=device)

    system_matrix = identity - weighted_Gd
    pre_E_tot = torch.linalg.solve(system_matrix, inc_field)
    pre_E_sca = weighted_Gs @ pre_E_tot

    return pre_E_sca
