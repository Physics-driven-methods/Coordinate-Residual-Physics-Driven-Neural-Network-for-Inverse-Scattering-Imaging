import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from config import batchSize, device, numSamples


def load_data(paths, num_samples=numSamples):
    es_data = []

    for i in range(1, num_samples + 1):
        re_es_path = f"{paths[0]}{i}.csv"
        im_es_path = f"{paths[1]}{i}.csv"

        re_es = pd.read_csv(re_es_path, header=None)
        im_es = pd.read_csv(im_es_path, header=None)

        es_data.append(
            (
                torch.tensor(
                    re_es.values,
                    dtype=torch.float32,
                    device=device,
                ),
                torch.tensor(
                    im_es.values,
                    dtype=torch.float32,
                    device=device,
                ),
            )
        )

    return es_data


class EsDataset(Dataset):
    def __init__(self, label_es):
        self.label_es = label_es

    def __len__(self):
        return len(self.label_es)

    def __getitem__(self, idx):
        return self.label_es[idx]


es_paths = (
    "./demo/loadData/reEs/reEs",
    "./demo/loadData/imEs/imEs",
)

es_data = load_data(es_paths)

es_tensor = torch.stack(
    [
        torch.cat(
            (
                sample[0].unsqueeze(0),
                sample[1].unsqueeze(0),
            ),
            dim=0,
        )
        for sample in es_data
    ],
    dim=0,
)

print(" Data loading success! ")

dataset = EsDataset(es_tensor)

dataLoader = DataLoader(
    dataset,
    batch_size=batchSize,
    shuffle=True,
)