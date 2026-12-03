"""Specialize only the depth-six single-query Pass A; compare machine code elsewhere."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
import tempfile
import textwrap

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from check_history import modules,load,build,fixture


def guarded(tmp):
    stock,unrolled=modules(tmp,'A')
    def split(mod):
        text=Path(mod.__file__).read_text(); a=text.index('            for k in ',text.index('# Pass A: dprob'));b=text.index('\n\n',a)
        return text[:a],text[a:b],text[b:]
    pre,old,post=split(stock);pre2,new,post2=split(unrolled);assert (pre,post)==(pre2,post2) and old!=new
    path=tmp/'hist_guarded.py';path.write_text(pre+'            if NB == 6 and NQ == 1:\n'+textwrap.indent(new,'    ')+'\n            else:\n'+textwrap.indent(old,'    ')+post)
    return stock,load('hist_guarded',path)


if __name__=='__main__':
    mode=sys.argv[1];assert mode in ('compile','interp')
    with tempfile.TemporaryDirectory() as t:
        tmp=Path(t);os.environ.update(TRITON_INTERPRET=str(int(mode=='interp')),TRITON_CACHE_DIR=str(tmp/'cache'),TRITON_DUMP_PTXAS_LOG='1');mods=guarded(tmp)
        if mode=='interp':
            import torch
            torch.set_num_threads(1)
            with ExitStack() as stack:
                load('shim',Path(sys.argv[2])).enable_interpreter_rne(stack)
                for depth,nq,pdt in ((6,1,'bf16'),(6,1,'fp32'),(5,3,'bf16')):
                    _,count=fixture(mods,'cpu',129,33,depth,nq,pdt)
                    print(json.dumps(dict(depth=depth,nq=nq,partial=pdt,elements=count,n=129,d=33,max_abs=0)),flush=True)
        else:
            read=lambda p:[json.loads(l) for l in p.read_text().splitlines()];rows=read(here.parent/'d-ref-rowbase'/'backward_resources.jsonl');prev={(r['depth'],r['nq'],r['partial']):r['candidate'] for r in read(here/'resources.jsonl') if r['mode']=='A'}
            for r in rows:
                key=(r['depth'],r['nq'],r['partial']);active=key[:2]==(6,1);expected=prev[key] if active else r['stock'];result=build(mods[1],'bwd',*key,None,True)
                print(json.dumps(dict(signature=list(key),calls=r['calls'],guard=active,expected_sass=result['sass_sha256']==expected['sass_sha256'],same_resources=result==expected,resources=result)),flush=True)
