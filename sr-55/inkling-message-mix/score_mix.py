"""Bound the wide FP32 message temporaries in Inkling inference, not training."""
import torch
from torch.nn import functional as F


def message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps, tile=256):
    if torch.is_grad_enabled():
        raise RuntimeError('score_mix requires inference_mode or no_grad')
    if tile < 1:
        raise ValueError('tile must be positive')
    n,d = prev_hidden.shape
    layers,q,_ = queries.shape
    states = [*prev_normed_blocks, F.rms_norm(prev_hidden.float(), (d,), eps=eps)]
    proj = queries.float().reshape(layers*q,d) * d**-0.5
    probs = torch.stack([F.linear(s.float(),proj) for s in states],dim=-1).softmax(-1)
    result = torch.empty((n,layers*q,d),dtype=torch.bfloat16,device=prev_hidden.device)
    for start in range(0,n,tile):
        ix = slice(start,start+tile)
        p = probs[ix]
        acc = p[:,:,:1] * states[0][ix].float().unsqueeze(1)
        for k in range(1,len(states)):
            acc.add_(p[:,:,k:k+1] * states[k][ix].float().unsqueeze(1))
        result[ix].copy_(acc)
        del acc
    return result.permute(1,0,2).reshape(layers,q,n,d)
