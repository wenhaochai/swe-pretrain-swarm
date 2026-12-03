"""Enumerate reference AR call sites and compile both backward schedules offline for aligned SM90 arguments."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent/'job'))
import model as M
import torch
import triton
from triton.compiler import ASTSource,make_backend
from triton.backends.compiler import GPUTarget
from triton.runtime.jit import MockTensor,create_function_from_signature


def inventory():
    cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16)
    torch.manual_seed(5657); mdl=M.Inkling2Mini(cfg); mdl.init_weights(5657)
    names={id(p):name for name,p in mdl.named_parameters()}; calls=Counter(); seen=set(); ar=M._BLOCK_AR
    def trace(bs,p,q,eps):
        name=names[id(q)]; assert name not in seen; seen.add(name)
        # CUDA hidden/block-history storage is BF16. Only the MLP's residual partial is FP32.
        calls[len(bs),1 if q.ndim==1 else q.shape[0],'fp32' if name.endswith('mlp_res_query') else 'bf16']+=1
        return ar(bs,p,q,eps)
    with patch.object(M,'_BLOCK_AR',trace):
        h=mdl.hidden(torch.arange(12),torch.tensor([0,12],dtype=torch.int32),12); mdl.lm_head(h).square().mean().backward()
    assert len(seen)==36 and all(dict(mdl.named_parameters())[k].grad is not None for k in seen)
    return calls


def lower(nb,nq,dtype,tiles):
    f=M.inkling_attnres._ar_bwd_kernel; target=GPUTarget('cuda',90,32); backend=make_backend(target)
    mt=lambda dtype:MockTensor(dtype); bf=mt(torch.bfloat16); fp=mt(torch.float32); p=bf if dtype=='bf16' else fp
    blocks=(bf,)*nb; assert nb>0; n,d=32768,1024; bn,bd,warps=M.inkling_attnres.BWD_CFG
    kp=max(2,triton.next_power_of_2(nb+1)); w=triton.next_power_of_2(kp*nq)
    binder=create_function_from_signature(f.signature,f.params,backend)
    bound,spec,options=binder(blocks,p,fp,fp,fp,fp,blocks,p,fp,n,d**-.5,d,nb,nq,kp,w,bn,bd,tiles,num_warps=warps)
    _,sig,const,attrs=f._pack_args(backend,options,bound,spec,options)
    assert attrs[(9,)] and all(attrs[(0,i)] for i in range(nb))
    log=StringIO()
    with redirect_stdout(log):
        binary=triton.compile(ASTSource(f,sig,const,attrs),target=target,options=options)
    regs,=re.findall(r'Used (\d+) registers',log.getvalue()); frame,=re.findall(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads',log.getvalue())
    programs=triton.cdiv(n,bn*tiles)
    return dict(tiles=tiles,regs=int(regs),shared=binary.metadata.shared,frame_spill=list(map(int,frame)),programs=programs,dq_bytes=programs*nq*d*4)


if __name__=='__main__':
    torch.set_num_threads(1); calls=inventory()
    with tempfile.TemporaryDirectory() as cache:
        os.environ.update(TRITON_CACHE_DIR=cache,TRITON_DUMP_PTXAS_LOG='1')
        for (nb,nq,p),count in sorted(calls.items()):
            print(json.dumps(dict(depth=nb,nq=nq,partial=p,calls=count,builds=[lower(nb,nq,p,t) for t in (16,4)])),flush=True)
