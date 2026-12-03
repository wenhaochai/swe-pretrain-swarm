"""Separate single-query mix forward values from its VJP in the paired TRAIN fit.
Crossed arms are diagnostic surrogate gradients, not candidate trainers.
"""
import json
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import mix_only_fit as m
f=m.f


class Route(f.torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, grad_path):
        assert value.shape==grad_path.shape and value.dtype==grad_path.dtype
        return value

    @staticmethod
    def backward(ctx, dy):
        return None,dy


def run(mode):
    assert mode in ('stock-fw','stock-vjp')
    stock=f.M._fused_block_attn_res; alternate=f.ar.block_attn_res
    fw,bw=(stock,alternate) if mode=='stock-fw' else (alternate,stock)
    def crossed(bs,p,q,eps):
        assert q.ndim==1
        with f.torch.no_grad(): y=fw(bs,p,q,eps)
        return Route.apply(y,bw(bs,p,q,eps))
    # one-only routes the three-query calls directly to the unmodified stock operator.
    with patch.object(f.ar,'block_attn_res',crossed): row=m.measure('one-only')
    row['treatment']=mode
    return row


if __name__=='__main__': print('[one-swap] '+json.dumps(run(sys.argv[1])),flush=True)
