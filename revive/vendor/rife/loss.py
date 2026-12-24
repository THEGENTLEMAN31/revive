import torch.nn as nn


class EPE(nn.Module):
    def forward(self, *a, **k):
        return 0.0


class SOBEL(nn.Module):
    def forward(self, *a, **k):
        return 0.0
