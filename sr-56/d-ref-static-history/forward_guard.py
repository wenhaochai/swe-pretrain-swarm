"""Guard only the forward weighted sum; check private auxiliaries as well as outputs."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from forward_history import modules,load,build


def guarded(tmp):
    stock,alt=modules(tmp,'B')
    def split(m):
        s=Path(m.__file__).read_text();i=s.index('        for k',s.index('# Pass B: probability-weighted'));j=s.index('        optr = Out',i);return s[:i],s[i:j],s[j:]
    a,old,b=split(stock);x,new,y=split(alt);assert a==x and b==y and old!=new
    path=tmp/'weighted_guard.py';path.write_text(a+'        if NB == 6 and NQ == 1:\n'+textwrap.indent(new,'    ')+'        else:\n'+textwrap.indent(old,'    ')+b);return stock,load('weighted_guard',path)


def compile_all(mods):
    inventory=[json.loads(l) for l in (here.parent/'d-ref-rowbase'/'backward_resources.jsonl').read_text().splitlines()];assert len(inventory)==15 and sum(r['calls'] for r in inventory)==36
    existing={(r['mode'],r['partial']):r['result'] for r in map(json.loads,(here/'forward_builds.jsonl').read_text().splitlines())}
    for r in inventory:
        kw=(r['depth'],r['nq'],r['partial']);target=kw[:2]==(6,1)
        a,b=[build(m,'fwd',*kw,None,True) for m in mods];ref=existing['B',kw[2]] if target else a;assert b==ref
        print(json.dumps(dict(signature=kw,calls=r['calls'],guard=target,sass=b['sass_sha256'],registers=b['registers'],matches='B' if target else 'stock')),flush=True)


def verify(mods,shim):
    import torch,triton
    torch.set_num_threads(1);gen=torch.Generator().manual_seed(5673)
    with ExitStack() as stack,torch.inference_mode():
        load('shim',shim).enable_interpreter_rne(stack)
        for nb,nq,dt in ((6,1,torch.float32),(6,1,torch.bfloat16),(5,3,torch.bfloat16)):
            n,d=33,129;kp=triton.next_power_of_2(nb+1);w=triton.next_power_of_2(nq*kp);bs=tuple(torch.randn(n,d,generator=gen).bfloat16() for _ in range(nb));p=torch.randn(n,d,generator=gen).to(dt);q=torch.randn(nq,d,generator=gen)
            def run(m):
                # Offsets leave sentinels on both sides of all three writable buffers.
                shapes=[(nq,n,d),(n,),(n,w)];out=[torch.full((torch.Size(s).numel()+2,),float('nan')) for s in shapes];views=[t[1:-1].view(s) for t,s in zip(out,shapes,strict=True)];bn,bd,nw=m.FWD_CFG
                m._ar_fwd_kernel[(triton.cdiv(n,bn),)](bs,p,q,*views,n,1e-6,d**-.5,D=d,NB=nb,NQ=nq,KP=kp,W=w,BLOCK_N=bn,BLOCK_D=bd,num_warps=nw)
                assert all(torch.isnan(t[[0,-1]]).all() for t in out) and all(torch.isfinite(t).all() for t in views);return views
            a,b=map(run,mods);assert all(torch.equal(x.view(torch.int32),y.view(torch.int32)) for x,y in zip(a,b,strict=True));print(json.dumps(dict(depth=nb,nq=nq,partial=str(dt),output=a[0].numel(),rstd=a[1].numel(),probs=a[2].numel(),same_bits=True)),flush=True)


if __name__=='__main__':
    cmd=sys.argv[1];assert cmd in ('compile','interp')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);os.environ.update(TRITON_INTERPRET=str(int(cmd=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1');mods=guarded(tmp)
        if cmd=='compile':compile_all(mods)
        else:verify(mods,Path(sys.argv[2]))
