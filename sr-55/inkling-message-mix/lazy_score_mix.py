"""Inference-only, indexable by loop-layer number. Not a tensor API."""
import torch
from torch.nn import functional as F


class _LayerMessages:
    def __init__(self, states, probs, tile):
        self.states,self.probs,self.tile = states,probs,tile

    def __getitem__(self, layer):
        n,_,q,_ = self.probs.shape
        weights = self.probs[:,layer]
        result = weights.new_empty((n,q,self.states[0].size(-1)),dtype=torch.bfloat16)
        for start in range(0,n,self.tile):
            ix = slice(start,start+self.tile)
            p = weights[ix]
            acc = p[:,:,:1] * self.states[0][ix].float().unsqueeze(1)
            for k in range(1,len(self.states)):
                acc.add_(p[:,:,k:k+1] * self.states[k][ix].float().unsqueeze(1))
            result[ix].copy_(acc)
        return result.transpose(0,1)


def message_attn_res_all(prev_normed_blocks, prev_hidden, queries, eps, tile=256):
    if torch.is_grad_enabled() or tile < 1:
        raise ValueError('lazy_score_mix requires no_grad and a positive tile')
    n,d = prev_hidden.shape
    layers,q,_ = queries.shape
    states = [*prev_normed_blocks,F.rms_norm(prev_hidden.float(),(d,),eps=eps)]
    proj = queries.float().reshape(layers*q,d) * d**-0.5
    probs = torch.stack([F.linear(s.float(),proj) for s in states],dim=-1).softmax(-1)
    return _LayerMessages(states,probs.view(n,layers,q,-1),tile)
