"""Check fused Triton dynamic_sconv forward/backward/scoring parity against pinned inkling_sconv."""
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
import dyn_sconv_triton as triton_sconv


def assert_exact(a,b,tag):
    assert a.dtype==b.dtype and a.shape==b.shape,(tag,a.dtype,b.dtype,a.shape,b.shape)
    bits=torch.int16 if a.dtype==torch.bfloat16 else torch.int32
    assert torch.isfinite(a).all() and torch.equal(a.view(bits),b.view(bits)),tag
    return a.numel()


def main():
    torch.set_num_threads(1);torch.manual_seed(5720)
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
                    g=torch.Generator().manual_seed(6000+N*13+C+(dt==torch.bfloat16))
                    x0=torch.randn((N,C),generator=g).to(dt)
                    din0=torch.randn((N,D),generator=g).to(dt)
                    stw0=torch.randn((4,1,C),generator=g)
                    wp0=torch.randn((KV*4,D),generator=g)
                    gy=torch.randn((N,C),generator=g).to(dt)

                    def run_one(mod,strided=False):
                        x=(x0.repeat_interleave(2,dim=0)[::2] if (strided and N>0) else x0.clone()).detach().requires_grad_(True)
                        din=din0.clone().detach().requires_grad_(True)
                        stw=stw0.clone().detach().requires_grad_(True)
                        wp=wp0.clone().detach().requires_grad_(True)
                        y=mod.dynamic_sconv(x,din,stw,wp,s1,s2,s3,KV)
                        y.backward(gy)
                        return y.detach(),x.grad.detach(),din.grad.detach(),stw.grad.detach(),wp.grad.detach()

                    r_stock=run_one(stock_sconv,False)
                    r_trit=run_one(triton_sconv,False)
                    r_str=run_one(triton_sconv,True)
                    for a,b,c in zip(r_stock,r_trit,r_str,strict=True):
                        unit_elems+=assert_exact(a,b,f'unit:{dt}:{N}:{C}')
                        assert_exact(a,c,f'strided:{dt}:{N}:{C}')

                    # Also check no_grad and inference_mode (stock inkling_sconv _setup saves unconditionally; triton_sconv guards is_grad_enabled()).
                    with torch.no_grad():
                        yn0=stock_sconv.dynamic_sconv(x0,din0,stw0,wp0,s1,s2,s3,KV)
                        yn1=triton_sconv.dynamic_sconv(x0,din0,stw0,wp0,s1,s2,s3,KV)
                        unit_elems+=assert_exact(yn0,yn1,f'nograd:{dt}:{N}:{C}')
                    with torch.inference_mode():
                        yi1=triton_sconv.dynamic_sconv(x0.clone(),din0.clone(),stw0.clone(),wp0.clone(),s1.clone(),s2.clone(),s3.clone(),KV)
                        unit_elems+=assert_exact(yn0,yi1,f'inf:{dt}:{N}:{C}')
                    unit_cases+=1
        print(json.dumps(dict(unit_cases=unit_cases,exact_unit_elements=unit_elems)),flush=True)

        # Reduced 12-layer trunk check: L3 and L9 hit dynamic_sconv twice each (K and V).
        cfg=dict(M.CONFIG,vocab=128,hidden=32,inter=48,heads=4,kv_heads=2,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=8,seq_len=64,checkpoint_loop=False)
        net=M.Inkling2Mini(cfg);net.init_weights(5721)
        ids=torch.tensor([5,9,127,4,8,12,127,3,7,11,15,19,23],dtype=torch.long)
        cu,_=M.doc_boundaries(ids[None],127);probe=torch.randn(len(ids),32)
        calls=[]
        orig_fwd=triton_sconv.dyn_sconv_triton_fwd
        def traced_fwd(*a):
            calls.append([a[0].shape[0],a[0].shape[1],a[-1]]);return orig_fwd(*a)

        def trunk_arm(mod):
            with patch.object(M,'dynamic_sconv',mod.dynamic_sconv):
                net.zero_grad(set_to_none=True)
                h=net.hidden(ids,cu,len(ids));(h*probe).sum().backward()
                return [h.detach().clone()]+[p.grad.detach().clone() for _,p in sorted(net.named_parameters()) if p.grad is not None]

        a=trunk_arm(stock_sconv)
        with patch.object(triton_sconv,'dyn_sconv_triton_fwd',traced_fwd):
            b=trunk_arm(triton_sconv)
        assert calls==[[13,32,2]]*4,calls
        trunk_elems=sum(assert_exact(x,y,'trunk') for x,y in zip(a,b,strict=True))
        # Scorer check under both no_grad and inference_mode (parameters created outside inference mode).
        net.eval();m_wrap=M._M(net,None,'cpu',64)
        with patch.object(M,'dynamic_sconv',stock_sconv.dynamic_sconv),torch.no_grad():
            z_ref=m_wrap.logits(ids[None])
        with patch.object(M,'dynamic_sconv',triton_sconv.dynamic_sconv):
            with torch.no_grad():
                z_ng=m_wrap.logits(ids[None])
            with torch.inference_mode():
                z_inf=m_wrap.logits(ids[None])
        score_elems=assert_exact(z_ref,z_ng,'score_ng')+assert_exact(z_ref,z_inf,'score_inf')
        print(json.dumps(dict(trunk_dyn_sconv_calls=len(calls),exact_trunk_elements=trunk_elems,exact_score_logits=score_elems)),flush=True)


if __name__=='__main__':main()
