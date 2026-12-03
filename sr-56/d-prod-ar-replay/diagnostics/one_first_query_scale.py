"""Replay the first stock single-query backward from the D32 fit, with identical cotangent."""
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
from one_dot_codegen import pair,module
from three_mix_vjp import stock,errors,torch


def capture():
    f=m.f; captured={}; orig=stock._BlockAttnRes.backward
    def backward(ctx,dy):
        result=orig(ctx,dy)
        if not captured and ctx.meta[0]==1:
            q,p,r,pr,*bs=ctx.saved_tensors
            def keep(x): return x.detach().clone()
            captured.update(q=keep(q.reshape(-1)),p=keep(p),bs=[keep(b) for b in bs],
                            dy=keep(dy[0]),ref=keep(result[0]),r=keep(r),pr=keep(pr[:,:len(bs)+1]))
        return result
    with patch.object(stock._BlockAttnRes,'backward',staticmethod(backward)):
        # Same first update (the probe windows are scored with stock eager evaluation).
        items=f.windows('/data/train/sessions.jsonl.gz',40,9); vals=f.run('stock',5657,items,1)
    assert vals[0]==5.979236602783203 and captured
    return captured


def replay(c,directory):
    p=c['p']; n,d=p.shape; q=c['q'].requires_grad_(); bs=c['bs']; dy=c['dy']; ref=c['ref']; scale=d**-.5
    fw,bw=pair(directory,'unrolled','gather'); path=directory/'dot_unrolled_gather_bw.py'
    src=path.read_text(); mark='        dq_acc *= scale'; assert src.count(mark)==1
    unscaled=module(directory/'late_scale.py',src.replace(mark,'        dq_acc *= 1.0'))._ar1_history_bwd
    rows={}; tiles={}; nonquery={}
    p=p.requires_grad_(); bs=[x.requires_grad_() for x in bs]
    with ExitStack() as stack:
        m.f.enable_interpreter_rne(stack)
        raw=stock._BlockAttnRes.apply(q,p,1e-6,*bs); stock_grads=torch.autograd.grad(raw[0],(q,p,*bs),dy)
        assert torch.equal(ref,stock_grads[0])
        stack.enter_context(patch.object(vjp,'_ar1_padded_fwd',fw)); stack.enter_context(patch.object(qa.ar,'_ar1_fwd_kernel',vjp.OrderedDot()))
        for name,kernel in [('per-tile',bw),('after-sum',unscaled)]:
            class Record:
                def __getitem__(self,grid):
                    def launch(*args,**kw):
                        kernel[grid](*args,**kw); tiles[name]=args[kernel.arg_names.index('DQ_PART_ptr')].clone()
                    return launch
            with patch.object(qa,'_ar1_history_bwd',Record()),qa.treatment(True,2):
                out=qa.ar._BlockAttnRes1Fn.apply(p,q,None,1e-6,torch.float32,*bs); r,pr=out.grad_fn.saved_tensors[3:5]
                grads=torch.autograd.grad(out,(q,p,*bs),dy)
                rows[name]=errors(ref,grads[0] if name=='per-tile' else grads[0]*scale)
                assert torch.equal(grads[0],tiles[name].sum(0))
                nonquery[name]={k:errors(x,y) for k,x,y in zip(['out','r','pr','partial',*[f'history{i}' for i in range(len(bs))]],
                    [raw[0],c['r'],c['pr'],*stock_grads[1:]],[out,r,pr,*grads[1:]],strict=True)}
    assert torch.equal(tiles['per-tile'],tiles['after-sum']*scale)
    return dict(n=n,d=d,depth=len(bs),tiles=tiles['per-tile'].shape[0],scale=scale,query=rows,nonquery=nonquery)


if __name__=='__main__':
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp: print('[first-query] '+json.dumps(replay(capture(),Path(tmp))),flush=True)
