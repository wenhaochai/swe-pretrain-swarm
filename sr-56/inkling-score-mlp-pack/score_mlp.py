"""Frozen scorer preparation; additional buffers contain weights only."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def prepare(model, paired=True):
    if model.training:
        raise ValueError('prepare a dedicated immutable eval instance after loading weights')
    total = 0
    for block in model.layers:
        w, u = block.gate_proj.weight, block.up_proj.weight
        if w.shape != u.shape or w.dtype != torch.float32 or u.dtype != w.dtype:
            raise ValueError('expected matching FP32 owner MLP projections')
        buf = torch.cat((w.bfloat16(), u.bfloat16()), dim=0)
        block.register_buffer('_score_gu', buf, persistent=False)
        block._score_paired = paired
        total += buf.nbytes
    return total


def project(h, packed, paired):
    if torch.is_grad_enabled():
        raise RuntimeError('frozen scorer projection is evaluation-only')
    if paired:
        g, u = F.linear(h, packed).chunk(2, dim=-1)
    else:
        wg, wu = packed.chunk(2, dim=0)
        g, u = F.linear(h, wg), F.linear(h, wu)
    return g.float(), u.float()
