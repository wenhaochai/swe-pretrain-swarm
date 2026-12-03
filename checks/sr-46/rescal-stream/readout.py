"""Bounded-memory training-time calibration prototype. No scoring-time state."""
import torch
import torch.nn.functional as F


@torch.no_grad()
def argument_marginals(hidden, head, targets, argument, *, chunk=64):
    """Raw FP32 linear head without bias; hidden must already be causal predictor rows.

    targets[i] is the next token to hidden[i], argument[i] selects fitting rows.
    For heads with caps, temperature, folded bonuses, etc. evaluate their actual
    scoring map instead. FP32 matmul here isn't production BF16 logit parity.
    """
    if chunk<=0 or hidden.ndim!=2 or head.ndim!=2 or hidden.shape[1]!=head.shape[1]:
        raise ValueError('incompatible chunk or linear projection')
    if hidden.dtype!=torch.float32 or head.dtype!=hidden.dtype or hidden.device!=head.device:
        raise ValueError('expected colocated FP32 head and hidden rows')
    if targets.shape!=(len(hidden),) or argument.shape!=targets.shape or targets.dtype!=torch.long or argument.dtype!=torch.bool or targets.device!=hidden.device or argument.device!=hidden.device:
        raise ValueError('unaligned targets or argument mask')
    chosen=argument.nonzero(as_tuple=True)[0];V=len(head);obs=torch.bincount(targets[chosen],minlength=V);exp=torch.zeros(V,dtype=torch.float64,device=head.device)
    if obs.numel()!=V: raise ValueError('target outside head vocabulary')
    for ix in chosen.split(chunk):
        if ix.numel(): exp+=F.linear(hidden.index_select(0,ix),head).double().softmax(-1).sum(0)
    return obs,exp


def residual(obs,exp,strength=.5):
    if obs.ndim!=1 or exp.shape!=obs.shape or not torch.isfinite(exp).all() or (exp<0).any() or (obs<0).any() or abs(float(exp.sum()-obs.sum()))>1e-7*max(1,float(obs.sum())):
        raise ValueError('invalid count vectors')
    return (strength*torch.log((obs.double()+1)/(exp+1))).float()
