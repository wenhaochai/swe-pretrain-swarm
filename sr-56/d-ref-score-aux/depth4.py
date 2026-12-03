"""Factor the two scoring-only stores to diagnose the depth-4 static code-size discontinuity."""
from contextlib import ExitStack
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('aux_probe',here/'probe.py');probe=importlib.util.module_from_spec(spec);spec.loader.exec_module(probe)


def variants(tmp):
    stock,alt=probe.modules(tmp);s=Path(alt.__file__).read_text()
    a=s.index('    if WRITE_AUX:'); b=s.index('\n\n',a); guard,rstd,probs=s[a:b].splitlines(); assert 'tl.store(Rstd' in rstd and 'tl.store(Probs' in probs
    start=s.index('def _score('); wrapper=s[start:]; end='    bn, bd, nw = FWD_CFG'; assert wrapper.count(end)==1
    mods={'both':stock,'neither':alt}
    for tag,line,alloc,args in [('rstd',rstd,'(N,)','qw, out, aux, out,'),('probs',probs,'(N, w)','qw, out, out, aux,')]:
        stores=line[4:]+'\n'+guard+'\n'+(rstd if tag=='probs' else probs)
        ws=wrapper.replace(end,'    aux = torch.empty('+alloc+', device=partial.device, dtype=torch.float32)\n'+end).replace('qw, out, out, out,',args)
        assert ws!=wrapper and ws.count('WRITE_AUX=False')==1
        path=tmp/(tag+'.py');path.write_text(s[:a]+stores+s[b:start]+ws);mods[tag]=probe.load('aux_'+tag,path)
    return mods


def compare(mods):
    old=[r for r in map(json.loads,(here/'build.jsonl').read_text().splitlines()) if r['depth']==4]; assert len(old)==2
    for r in old:
        for tag,m in mods.items():
            n=32767 if '--ragged' in sys.argv else 32768
            val=probe.build(m,'fwd',4,1,r['partial'],None,True,constants={} if tag=='both' else {'WRITE_AUX':False},n=n)
            if n==32768 and tag in ('both','neither'):assert val==r['stock' if tag=='both' else 'score']
            print(json.dumps(dict(n=n,partial=r['partial'],aux=tag,resources=val)),flush=True)


def verify(mods,shim):
    import torch
    torch.set_num_threads(1);gen=torch.Generator().manual_seed(5669);n,d=19,129
    with ExitStack() as stack:
        probe.load('shim',shim).enable_interpreter_rne(stack)
        for dt in (torch.float32,torch.bfloat16):
            p=torch.randn(n,d,generator=gen).to(dt);bs=[torch.randn(n,d,generator=gen).bfloat16() for _ in range(4)];q=torch.randn(d,generator=gen)
            with torch.inference_mode():
                ref=mods['both']._BlockAttnRes.apply(q,p,1e-6,*bs);assert torch.isfinite(ref).all()
                for k in ('neither','rstd','probs'):assert torch.equal(mods[k]._dispatch(q,p,1e-6,*bs),ref)
            print(json.dumps(dict(n=n,d=d,partial=str(dt),elements=ref.numel(),three_pair_max_abs=0)),flush=True)


if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('compile','interp')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);os.environ.update(TRITON_INTERPRET=str(int(mode=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1');mods=variants(tmp)
        if mode=='compile':compare(mods)
        else:verify(mods,Path(sys.argv[2]))
