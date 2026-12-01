"""Run the frozen and opt-in forward kernels with Triton's CPU interpreter."""
import importlib.util,os,subprocess,sys,tempfile
from pathlib import Path
import torch
src=Path(__file__).resolve().parent;sys.path.insert(0,str(src));import model as M
assert os.environ.get('TRITON_INTERPRET')=='1'
torch.set_num_threads(1);torch.manual_seed(5356)
modes={():torch.float32,('--bf16',):torch.bfloat16,('--fp16',):torch.float16};query32="--query32" in sys.argv;dtype=modes[tuple(a for a in sys.argv[1:] if a!="--query32")];low=dtype!=torch.float32
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'frozen_model.py';path.write_bytes(subprocess.check_output(['git','-C',str(src),'show','d5ae274:sr-53/inkling-ce-pilot/model.py']))
    spec=importlib.util.spec_from_file_location('frozen_model',path);base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    # Interpreter loop bounds contain one-element arrays; newer NumPy rejects int(array).
    def scalar_range(*args):return range(*(a.handle.data.item() if hasattr(a,'handle') else a for a in args))
    for m in (M,base):m._inkling_attn_fwd_kernel.fn.__globals__['range']=scalar_range
    for cuts in (([0,1,127,191,259],[0,1089]) if low else ([0,256],[0,64,256],[0,65,257],[0,1,127,191,259])):
        n=cuts[-1];H,KV,D,R=(6,2,64,1024) if low else (2,1,32,67);idx=torch.arange(n);ds=torch.tensor(cuts,dtype=torch.int32)[torch.searchsorted(torch.tensor(cuts[1:]),idx,right=True)]
        q=torch.randn(n,H,D);k=torch.randn(n,KV,D);v=torch.randn_like(k);r=torch.randn(n,H,R);s=torch.randn(n,H)
        if low:q,k,v,r=(t.to(dtype) for t in (q,k,v,r))
        for w in (0,1024 if low else 129):
            results=[]
            arms=[(base._inkling_attn_fwd_kernel,{},64),(M._inkling_attn_fwd_kernel,{},64)]
            arms.append((M._inkling_attn_fwd_kernel,{},32) if query32 else (M._inkling_attn_fwd_kernel,{"INTERIOR":True},64))
            for kernel,kw,bm in arms:
                out=torch.empty_like(q);lse=torch.empty_like(s)
                kernel[((n+bm-1)//bm,H)](q,k,v,r,s,ds,out,lse,*q.stride()[:2],*k.stride()[:2],*r.stride()[:2],s.stride(0),n,D**-.5,H=H,GQA_GROUPS=H//KV,HD=D,REL_EXTENT=R,WINDOW=w,IS_SLIDING=bool(w),BLOCK_M=bm,BLOCK_N=64,**kw)
                assert torch.isfinite(out).all() and torch.isfinite(lse).all();results.append((out,lse))
            assert all(torch.equal(x,y) for res in results[1:] for x,y in zip(results[0],res))
            print('exact output/LSE',cuts,w,flush=True)
            if low:
                from interior_oracle import oracle
                ro,rl=oracle(q,k,v,r,s,ds,w);o,l=results[-1];err=(o.float()-ro.float()).abs().max().item();le=(l-rl).abs().max().item()
                print('oracle max abs output/LSE',err,le,flush=True);assert err<=(0.002 if dtype==torch.float16 else 0.016) and le<=2e-5
