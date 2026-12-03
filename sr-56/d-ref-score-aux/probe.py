"""Skip backward-only AttnRes auxiliaries in no-grad CUDA forwards. Research only."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'d-ref-rowbase'))
from probe_row import build,load


def modules(tmp):
    p=Path('/opt/start/data_ref/inkling_attnres.py'); raw=p.read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='101ed19b41bb76b506b84e771cfe7a4b2c1094d7b825b09fa6987451a2b07fc9'
    s=raw.decode(); fwd,sep,tail=s.partition('def _ar_bwd_kernel'); assert sep
    a='BLOCK_D: tl.constexpr,\n'; assert fwd.count(a)==1; fwd=fwd.replace(a,'BLOCK_D: tl.constexpr, WRITE_AUX: tl.constexpr = True,\n')
    a=fwd.index('    tl.store(Rstd'); b=fwd.index('\n\n',a); stores=fwd[a:b]; assert stores.count('tl.store')==2
    fwd=fwd[:a]+'    if WRITE_AUX:\n'+'\n'.join('    '+line for line in stores.splitlines())+fwd[b:]; s=fwd+sep+tail
    # Derive no-grad launch from the exact stock wrapper; keep training's .apply call intact.
    body=s.split('    def forward(ctx, query, partial, eps, *blocks):\n',1)[1].split('        ctx.save_for_backward',1)[0]
    body='\n'.join(line[4:] for line in body.splitlines() if ' = torch.empty(' not in line or 'out = ' in line)
    assert 'rstd = ' not in body and 'probs = ' not in body
    body=body.replace('qw, out, rstd, probs,','qw, out, out, out,').replace('num_warps=nw','WRITE_AUX=False, num_warps=nw'); assert 'WRITE_AUX=False' in body
    a='out = _BlockAttnRes.apply(query, partial, eps, *normed_blocks)'; assert s.count(a)==1
    s=s.replace(a,'out = _dispatch(query, partial, eps, *normed_blocks)'); s+='\n\ndef _score(query, partial, eps, *blocks):\n'+body+'\n    return out\n\ndef _dispatch(query, partial, eps, *blocks):\n    if torch.is_grad_enabled():\n        return _BlockAttnRes.apply(query, partial, eps, *blocks)\n    return _score(query, partial, eps, *blocks)\n'
    path=tmp/'score_aux.py'; path.write_text(s);return load('aux_stock',p),load('aux_alt',path)


def parity(mods,shim):
    from unittest.mock import patch
    import torch
    stock,alt=mods; torch.set_num_threads(1)
    with ExitStack() as stack:
        load('parity_shim',shim).enable_interpreter_rne(stack)
        for depth,nq in ((1,3),(3,1),(5,3)):
            n,d=17,65; gen=torch.Generator().manual_seed(5664+depth)
            def rand(shape,dt):return torch.randn(shape,generator=gen,dtype=torch.float32).to(dt).requires_grad_()
            p=rand((n,d),torch.bfloat16 if nq==3 else torch.float32);q=rand((3,1,d) if nq==3 else (d,),torch.float32);bs=[rand((n,d),torch.bfloat16) for _ in range(depth)];dy=rand((nq,n,d),torch.float32).detach()
            ys=[];gs=[]
            for fn in (stock._BlockAttnRes.apply,alt._dispatch):
                y=fn(q,p,1e-6,*bs);ys.append(y.detach());gs.append(torch.autograd.grad(y,(q,p,*bs),dy))
            assert all(torch.isfinite(a).all() and torch.equal(a,b) for a,b in zip((ys[0],*gs[0]),(ys[1],*gs[1]),strict=True))
            with patch.object(alt,'_score',wraps=alt._score) as score:
                for ctx in (torch.no_grad,torch.inference_mode):
                    with ctx():
                        out=alt._dispatch(q,p,1e-6,*bs); assert torch.equal(out,ys[0]) and not out.requires_grad
                assert score.call_count==2
            print(json.dumps(dict(depth=depth,nq=nq,output_elements=ys[0].numel(),grad_elements=sum(v.numel() for v in gs[0]),max_abs=0)),flush=True)


if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('compile','interp')
    with tempfile.TemporaryDirectory() as td:
        tmp=Path(td); os.environ.update(TRITON_INTERPRET=str(int(mode=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1');mods=modules(tmp)
        if mode=='interp':parity(mods,Path(sys.argv[2]))
        else:
            rows=[json.loads(l) for l in (here.parent/'d-ref-rowbase'/'backward_resources.jsonl').read_text().splitlines()];assert len(rows)==15
            for r in rows:
                kw=(r['depth'],r['nq'],r['partial']);a=build(mods[0],'fwd',*kw,None,True);b=build(mods[1],'fwd',*kw,None,True,constants={'WRITE_AUX':False}); print(json.dumps(dict(depth=kw[0],nq=kw[1],partial=kw[2],calls=r['calls'],stock=a,score=b)),flush=True)
