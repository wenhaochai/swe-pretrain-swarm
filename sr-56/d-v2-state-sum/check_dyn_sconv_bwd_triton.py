"""Check fused Triton dx + single-buffer tap-streamed dw backward against pinned inkling_sconv."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

here=Path(__file__).resolve().parent;os.environ['TRITON_INTERPRET']='1'
sys.path[:0]=[str(here),'/opt/start/data_ref',str(Path(sys.argv[1]).resolve())]
import torch
import inkling_sconv as stock_sconv
import model as M
from check_parity import enable_interpreter_rne
import dyn_sconv_bwd_triton as full_sconv


def assert_exact(a,b,tag):
    assert a.dtype==b.dtype and a.shape==b.shape,(tag,a.dtype,b.dtype,a.shape,b.shape)
    bits=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    assert torch.isfinite(a).all() and torch.equal(a.view(bits),b.view(bits)),tag
    return a.numel()


def main():
    torch.set_num_threads(1);torch.manual_seed(5730)
    with ExitStack() as st:
        enable_interpreter_rne(st)
        unit_cases=unit_elems=0
        for dt in (torch.float32,torch.bfloat16):
            for N in (0,1,2,3,4,17,33,65):
                for KV,hd,D in ((2,16,32),(4,64,128)):
                    C=KV*hd
                    cu_list=[0]
                    if N>0:
                        for p in (1,3,4,11,32):
                            if 0<p<N:cu_list.append(p)
                        cu_list.append(N)
                    cu=torch.tensor(sorted(set(cu_list)),dtype=torch.int32)
                    _,_,_,s1,s2,s3=M.build_doc_meta(cu,N,16,0.37) if N>0 else (None,None,None,torch.zeros((0,1)),torch.zeros((0,1)),torch.zeros((0,1)))
                    g=torch.Generator().manual_seed(7000+N*13+C+(dt==torch.bfloat16))
                    x0=torch.randn((N,C),generator=g).to(dt)
                    din0=torch.randn((N,D),generator=g).to(dt)
                    stw0=torch.randn((4,1,C),generator=g)
                    wp0=torch.randn((KV*4,D),generator=g)
                    gy0=torch.randn((N,C),generator=g).to(dt)

                    def run_one(mod,strided=False):
                        x=(x0.repeat_interleave(2,dim=0)[::2] if (strided and N>0) else x0.clone()).detach().requires_grad_(True)
                        gy=(gy0.repeat_interleave(2,dim=0)[::2] if (strided and N>0) else gy0.clone())
                        din=din0.clone().detach().requires_grad_(True)
                        stw=stw0.clone().detach().requires_grad_(True)
                        wp=wp0.clone().detach().requires_grad_(True)
                        y=mod.dynamic_sconv(x,din,stw,wp,s1,s2,s3,KV)
                        y.backward(gy)
                        return y.detach(),x.grad.detach(),din.grad.detach(),stw.grad.detach(),wp.grad.detach()

                    r_stock=run_one(stock_sconv,False)
                    r_full=run_one(full_sconv,False)
                    r_str=run_one(full_sconv,True)
                    for a,b,c in zip(r_stock,r_full,r_str,strict=True):
                        unit_elems+=assert_exact(a,b,f'unit:{dt}:{N}:{C}')
                        assert_exact(a,c,f'strided:{dt}:{N}:{C}')
                    unit_cases+=1
        print(json.dumps(dict(unit_cases=unit_cases,exact_unit_elements=unit_elems)),flush=True)

        # Production-shape dw reduction check at N=32768, C=256 (PyTorch reduction path without 32768-row Python interpreter loop).
        N_p,KV_p,hd_p=32768,4,64;C_p=KV_p*hd_p
        g=torch.Generator().manual_seed(7100)
        xp=torch.randn((N_p,C_p),generator=g,dtype=torch.bfloat16)
        gyp=torch.randn((N_p,C_p),generator=g,dtype=torch.bfloat16)
        dwp=torch.randn((N_p,KV_p,1,4),generator=g)
        stp=torch.randn((4,1,C_p),generator=g)
        s1p=torch.randint(0,2,(N_p-1,1),generator=g).float()
        s2p=torch.randint(0,2,(N_p-2,1),generator=g).float()
        s3p=torch.randint(0,2,(N_p-3,1),generator=g).float()
        _,dd_ref,ds_ref=stock_sconv.dyn_sconv_bwd(gyp,xp,dwp,stp,s1p,s2p,s3p,KV_p)
        with patch.object(full_sconv,'_dyn_sconv_dx_kernel',new={(N_p//16,KV_p):lambda *a,**k:None}):
            _,dd_alt,ds_alt=full_sconv.dyn_sconv_bwd_full(gyp,xp,dwp,stp,s1p,s2p,s3p,KV_p)
        prod_dw_elems=assert_exact(dd_ref,dd_alt,'prod_dd')+assert_exact(ds_ref,ds_alt,'prod_ds')
        print(json.dumps(dict(prod_n=N_p,prod_c=C_p,exact_prod_dw_elements=prod_dw_elems)),flush=True)

        # Reduced 12-layer trunk forward+backward+scoring check.
        cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=4,kv_heads=2,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=64,checkpoint_loop=False)
        net=M.Inkling2Mini(cfg);net.init_weights(5731)
        ids=torch.tensor([5,9,127,4,8,12,127,3,7,11,15,19,23],dtype=torch.long)
        cu,_=M.doc_boundaries(ids[None],127);probe=torch.randn(len(ids),32)
        bwd_calls=[]
        orig_bwd=full_sconv.dyn_sconv_bwd_full
        def traced_bwd(*a):
            bwd_calls.append([a[0].shape[0],a[0].shape[1],a[-1]]);return orig_bwd(*a)

        def trunk_arm(mod):
            with patch.object(M,'dynamic_sconv',mod.dynamic_sconv):
                net.zero_grad(set_to_none=True)
                h=net.hidden(ids,cu,len(ids));(h*probe).sum().backward()
                return [h.detach().clone()]+[p.grad.detach().clone() for _,p in sorted(net.named_parameters()) if p.grad is not None]

        a=trunk_arm(stock_sconv)
        with patch.object(full_sconv,'dyn_sconv_bwd_full',traced_bwd):
            b=trunk_arm(full_sconv)
        assert bwd_calls==[[13,32,2]]*4,bwd_calls
        trunk_elems=sum(assert_exact(x,y,'trunk') for x,y in zip(a,b,strict=True))
        print(json.dumps(dict(trunk_dyn_sconv_bwd_calls=len(bwd_calls),exact_trunk_elements=trunk_elems)),flush=True)


if __name__=='__main__':main()
