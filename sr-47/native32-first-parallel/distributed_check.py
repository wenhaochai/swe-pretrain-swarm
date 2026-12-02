"""Run with two local torchrun/Gloo ranks. Compare production reduction hooks to dense synchronous gradients."""
import argparse
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
import torch.distributed as dist
sys.path[:0] = [str(Path(__file__).resolve().parent/'recipe'), '/task']
import model as M
import train as T


def production_functions():
    # Run the actual nested hook and side-buffer code, not a second implementation.
    source=inspect.getsource(T.main); start=source.index('    gW = '); end=source.index('    # warm-up',start)
    source='def build(model,opt,loader,device,bl,T,cos,sin,args):\n'+source[start:end]+'    return fwd_bwd,wait\n'
    env=dict(vars(T)); exec(source,env); return env['build']


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('out',type=Path); a=parser.parse_args()
    torch.set_num_threads(1); dist.init_process_group('gloo'); rank=dist.get_rank(); assert dist.get_world_size()==2
    cfg=dict(M.CONFIG,hidden=16,inter=32,layers=6,heads=2,kv_heads=2,head_dim=8)
    model,ref=(M.Qwen3(cfg) for _ in range(2)); model.init_weights(0); ref.load_state_dict(model.state_dict()); opt,ropt=T.MuonH(model),T.MuonH(ref)
    assert [b.parallel for b in model.layers]==[True]+[False]*5
    loader=SimpleNamespace(); n=32; device=torch.device('cpu'); co,si=M.rope_tables(n,8,cfg['rope_theta'],device)
    fwd,wait=production_functions()(model,opt,loader,device,1,n,co,si,SimpleNamespace(sparse_embed_reduce=True,ce_chunk=7))
    src=T.load_tokens('/data/train'); w=torch.ones(n); w[-1]=0; rows=[]
    for step in range(2):
        pair=torch.tensor(np.array(src[2*n*step:2*n*(step+1)],dtype=np.int64)).reshape(2,n); loader.uniq=pair.unique(); x=pair[rank]; cu,mx=M.doc_boundaries(x[None]); loss=fwd(x,cu,mx); opt.step(.01,.004,wait)
        h=ref.hidden(x,co,si,cu,n); gw=torch.empty_like(ref.lm_head.weight); other=T.ChunkedCE.apply(h,ref.lm_head.weight,x.roll(-1),w,7,gw); other.backward(); ref.lm_head.weight.grad=gw
        assert torch.equal(loss.detach(),other.detach())
        for p in ref.parameters(): dist.all_reduce(p.grad); p.grad.div_(2)
        ropt.step(.01,.004); diff=replica=0.
        for p,q in zip(model.parameters(),ref.parameters()):
            other=p.detach().clone(); dist.broadcast(other,0); replica=max(replica,float((p.detach()-other).abs().max())); diff=max(diff,float((p.detach()-q.detach()).abs().max()))
        assert replica==0 and diff==0,(step,replica,diff)
        rows.append(dict(step=step+1,global_unique_rows=loader.uniq.numel(),replica_max_abs=replica,dense_reference_max_abs=diff)); model.zero_grad(set_to_none=True); ref.zero_grad(set_to_none=True)
    if rank==0: a.out.write_text(json.dumps(rows,indent=2)+'\n'); print(rows,flush=True)
    dist.destroy_process_group()


if __name__=='__main__': main()
