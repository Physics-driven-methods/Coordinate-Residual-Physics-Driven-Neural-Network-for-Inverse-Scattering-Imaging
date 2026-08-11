import math
import torch


freq = 4e9
lamda = 3e8 / freq
size_DOI = 0.15
M = 64
omega = 2 * math.pi * freq
mu0 = 4 * math.pi * 1e-7
epsilon0 = 1 / (36 * math.pi) * 1e-9
d = size_DOI / M
celldia = math.sqrt(d ** 2 / math.pi) * 2
cellrad = celldia / 2

steps = 300
lr = 1e-3
batchSize = 1
numSamples = 1

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GRID_SIZE = 64
CHECKPOINT_PATH = "./demo.pth"
RESULT_PATH = "./demo.mat"
