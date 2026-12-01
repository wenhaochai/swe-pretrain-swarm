"""Inkling2Mini.message_attn_res_all replacement, preserving within-token mixing."""
import torch
from torch.nn import functional as F


def message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps):
    n,d = prev_hidden.shape
    layers,q,_ = queries.shape
    p = F.rms_norm(prev_hidden.float(), (d,), eps=eps)
    states = [s.float() for s in prev_normed_blocks] + [p]
    proj = queries.float().reshape(layers*q,d) * d**-0.5
    probs = torch.stack([F.linear(s,proj) for s in states],dim=-1).softmax(-1)
    # One small reduction per token; avoid an N x (layers*q) x D product per state.
    out = torch.bmm(probs,torch.stack(states,dim=1))
    return out.to(torch.bfloat16).permute(1,0,2).reshape(layers,q,n,d)
