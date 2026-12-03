"""Is it useful to stack the two backward-only specializations? Compare their marginal static cost."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from guarded import guarded,load,build,fixture
from backward_only import modules as row_modules


def modules(tmp):
    stock,hist=guarded(tmp);_,row=row_modules(tmp)
    def loop_region(m):
        src=Path(m.__file__).read_text();a=src.index('        # Pass A: dprob');b=src.index('        # Pass B: state grads',a);return src[a:b]
    before,after=loop_region(stock),loop_region(hist);assert before!=after
    src=Path(row.__file__).read_text();assert src.count(before)==1
    path=tmp/'composed.py';path.write_text(src.replace(before,after));return stock,load('hist_and_row',path)


def compile_all(mod):
    rowbase=[json.loads(l) for l in (here.parent/'d-ref-rowbase'/'backward_resources.jsonl').read_text().splitlines()]
    history=json.loads((here/'guarded_results.json').read_text())['builds'];assert len(rowbase)==len(history)==15
    for r,h in zip(rowbase,history,strict=True):
        key=(r['depth'],r['nq'],r['partial']);assert list(key)==h['signature'];combo=build(mod,'bwd',*key,True,True)
        fallback=build(mod,'bwd',*key,False,True) if h['guard'] else None
        def brief(x):return [x['instructions']-x['opcodes'].get('NOP',0),x['registers'],x['stack_spill']]
        print(json.dumps(dict(signature=list(key),calls=r['calls'],stock=brief(r['stock']),row=brief(r['bounded']),history=brief(h['resources']),both=brief(combo),both_sass=combo['sass_sha256'],same_row_sass=combo['sass_sha256']==r['bounded']['sass_sha256'],wide_matches_history=None if fallback is None else fallback==h['resources'])),flush=True)


if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('interp','compile')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);os.environ.update(TRITON_INTERPRET=str(int(mode=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1');mods=modules(tmp)
        if mode=='compile':compile_all(mods[1])
        else:
            import torch
            from unittest.mock import patch
            torch.set_num_threads(1)
            with ExitStack() as stack:
                load('shim',Path(sys.argv[2])).enable_interpreter_rne(stack)
                for depth,nq,pdt in ((6,1,'bf16'),(6,1,'fp32'),(5,3,'bf16')):
                    for wide in (False,True):
                        from contextlib import nullcontext
                        with patch.object(mods[1],'_narrow',return_value=False) if wide else nullcontext():
                            _,n=fixture(mods,'cpu',129,33,depth,nq,pdt)
                        print(json.dumps(dict(signature=[depth,nq,pdt],n=129,d=33,forced_wide=wide,exact_elements=n)),flush=True)
