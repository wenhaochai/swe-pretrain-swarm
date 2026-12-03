"""Compare preclip gradients and post-SGD weights, not just scalar trajectories. No checkpoints emitted."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import mix_only_fit as m
import one_query_actual as qa
import one_padded_vjp as vjp
from one_dot_codegen import pair

torch=qa.torch


def snapshot(kind,net):
    result={}
    for n,p in net.named_parameters():
        x=p if kind=='params' else p.grad
        result[n]=None if x is None else x.detach().clone()
    return result


def compare(a,b):
    assert a.keys()==b.keys()
    elements=changed=present=0; maximum=0.; unequal=[]; missing=[]; bitwise=0
    for n,x in a.items():
        y=b[n]
        if x is None or y is None:
            if x is not y: missing.append(n)
            continue
        assert x.shape==y.shape and x.dtype==y.dtype and torch.isfinite(x).all() and torch.isfinite(y).all()
        present+=1; elements+=x.numel(); count=int((x!=y).sum()); changed+=count
        if count:
            unequal.append(n); maximum=max(maximum,(x.float()-y.float()).abs().max().item())
        if not torch.equal(x.contiguous().reshape(-1).view(torch.uint8),y.contiguous().reshape(-1).view(torch.uint8)): bitwise+=1
    return dict(named=len(a),present=present,elements=elements,changed=changed,bitwise_unequal_tensors=bitwise,unequal=unequal,missing=missing,max_abs=maximum)


def main():
    control={}; rows=[]
    def save(kind,step,net): control[kind,step]=snapshot(kind,net)
    stock=m.measure('stock',observe=save)
    with tempfile.TemporaryDirectory() as tmp:
        for pick in ('mask','gather'):
            states=[]
            def check(kind,step,net): states.append(dict(kind=kind,step=step,**compare(control[kind,step],snapshot(kind,net))))
            with ExitStack() as stack:
                fw,bw=pair(Path(tmp),'unrolled',pick)
                stack.enter_context(patch.object(vjp,'_ar1_padded_fwd',fw)); stack.enter_context(patch.object(qa,'_ar1_history_bwd',bw))
                stack.enter_context(patch.object(m.f.ar,'_ar1_fwd_kernel',vjp.OrderedDot())); stack.enter_context(qa.treatment(True,2))
                fit=m.measure('one-only',observe=check)
            assert [(r['kind'],r['step']) for r in states]==list(control) and len(states)==7
            rows.append(dict(pick=pick,fit=fit,states=states)); print('[state-arm] '+json.dumps(rows[-1]),flush=True)
    return dict(stock=stock,arms=rows)


if __name__=='__main__': print('[state-fit] '+json.dumps(main()),flush=True)
