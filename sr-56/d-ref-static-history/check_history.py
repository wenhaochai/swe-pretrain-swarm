"""Compile-time history tuple indexing in the backward only; no forward or scheduling changes."""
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
from bench_native import fixture


def modules(tmp,mode):
    path=Path('/opt/start/data_ref/inkling_attnres.py');src=path.read_bytes()
    assert hashlib.sha256(src).hexdigest()=='101ed19b41bb76b506b84e771cfe7a4b2c1094d7b825b09fa6987451a2b07fc9'
    prefix,sep,tail=src.decode().partition('def _ar_bwd_kernel(');assert sep
    a,sep2,b=tail.partition('        # Pass B:');assert sep2
    def unroll(s):
        assert s.count('for k in range(NB):')==1 and s.count('_pick(S, k)')==1
        return s.replace('for k in range(NB):','for k in tl.static_range(NB):').replace('_pick(S, k)','S[k]').replace('_pick(dS, k)','dS[k]')
    assert mode in ('A','B','AB') and b.count('_pick(dS, k)')==1
    alt=tmp/('history_'+mode+'.py');alt.write_text(prefix+sep+(unroll(a) if 'A' in mode else a)+sep2+(unroll(b) if 'B' in mode else b))
    return load('stock_history',path),load('hist_'+mode,alt)


if __name__=='__main__':
    cmd,mode=sys.argv[1:3];assert cmd in ('interp','compile')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);os.environ.update(TRITON_INTERPRET=str(int(cmd=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1');mods=modules(tmp,mode)
        if cmd=='interp':
            import torch
            torch.set_num_threads(1)
            with ExitStack() as stack:
                load('shim',Path(sys.argv[3])).enable_interpreter_rne(stack)
                for depth,nq,pdt in ((3,3,'bf16'),(6,1,'fp32')):
                    n,d=17,65;_,count=fixture(mods,'cpu',n,d,depth,nq,pdt)
                    print(json.dumps(dict(mode=mode,n=n,d=d,depth=depth,nq=nq,partial=pdt,elements=count,max_abs=0)),flush=True)
        else:
            raws=(here.parent/'d-ref-rowbase'/'backward_resources.jsonl').read_text().splitlines()
            for row in map(json.loads,raws):
                dep,nq,pdt=row['depth'],row['nq'],row['partial']
                if (dep,nq,pdt) not in ((1,3,'bf16'),(3,3,'bf16'),(5,3,'bf16'),(6,1,'fp32'),(6,1,'bf16')):continue
                s=build(mods[1],'bwd',dep,nq,pdt,None,True)
                print(json.dumps(dict(mode=mode,depth=dep,nq=nq,partial=pdt,stock=row['stock'],candidate=s)),flush=True)
