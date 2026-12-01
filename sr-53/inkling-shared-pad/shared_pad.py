"""Shared zero-padded input for Inkling's static four-tap short convolution."""
import math
from torch.nn import functional as F


def static_sconv(x, w3, same1, same2, same3):
    xf = x.float()
    w = w3.squeeze(1).float()
    n = xf.shape[0]
    padded = F.pad(xf, (0, 0, 3, 0))
    y = xf * w[0]
    for lag, same in enumerate((same1, same2, same3), 1):
        if n > lag:
            mask = F.pad(same, (0, 0, lag, 0))
            y = y + (padded[3-lag:3-lag+n] * mask) * w[lag]
    return ((y + xf) * (1.0 / math.sqrt(5.0))).to(x.dtype)
