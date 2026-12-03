"""Isolate static history indexing in either forward pass at depth six, stock backward."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from check_history import load,build,fixture


def modules(tmp,mode):
    path=Path('/opt/start/data_ref/inkling_attnres.py');src=path.read_bytes()
    assert hashlib.sha256(src).hexdigest()=='101ed19b41bb76b506b84e771cfe7a4b2c1094d7b825b09fa6987451a2b07fc9'
    pre,sep,rest=src.decode().partition('    # Pass B: probability-weighted');b,sep2,tail=rest.partition('def _ar_bwd_kernel(');assert sep and sep2
    def unroll(s):
        import re
        assert s.count('for k in range(NB):')==s.count('_pick(S, k)')==1
        # Do not reuse a rolled loop's tensor-valued k for a static constexpr.
        start=s.index('for k in range(NB):');s1=s[:start];s2=s[start:]
        key='ka' if s is pre else 'kb'
        return s1+re.sub(r'\bk\b',key,s2.replace('for k in range(NB):','for k in tl.static_range(NB):').replace('_pick(S, k)','S[k]'))
    assert mode in ('A','B','AB');alt=tmp/('fwd_'+mode+'.py');alt.write_text((unroll(pre) if 'A' in mode else pre)+sep+(unroll(b) if 'B' in mode else b)+sep2+tail)
    return load('stock_forward',path),load('forward_'+mode,alt)


if __name__=='__main__':
    cmd=sys.argv[1];assert cmd in ('interp','compile')
    with tempfile.TemporaryDirectory() as t,ExitStack() as stack:
        tmp=Path(t);os.environ.update(TRITON_INTERPRET=str(int(cmd=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1')
        if cmd=='interp':
            import torch
            torch.set_num_threads(1);load('shim',Path(sys.argv[2])).enable_interpreter_rne(stack)
        for dt in ('bf16','fp32'):
            for mode in ('stock','A','B','AB'):
                mods=modules(tmp,'A' if mode=='stock' else mode)
                if cmd=='compile':r=build(mods[int(mode!='stock')],'fwd',6,1,dt,None,True)
                elif mode=='stock':continue
                else:
                    _,n=fixture(mods,'cpu',27,129,6,1,dt);r=dict(exact_elements=n)
                print(json.dumps(dict(mode=mode,partial=dt,result=r)),flush=True)
