"""Factorial on the ordered-dot loop and scalar selection; generate only from our own sources."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))


def module(path,source):
    path.open('x').write(source)
    spec=importlib.util.spec_from_file_location(path.stem,path); mod=importlib.util.module_from_spec(spec)
    sys.modules[path.stem]=mod; spec.loader.exec_module(mod); return mod


def pair(directory,loop,pick):
    f=(root/'one_padded_kernel.py').read_text(); b=(root/'one_history_kernel.py').read_text()
    if loop=='rolled':
        orig='for i in tl.static_range(chunks):'; assert f.count(orig)==1
        f=f.replace(orig,'for i in range(chunks):')
    if pick=='gather':
        orig='tl.where(idx == i, terms, 0.)'; assert f.count(orig)==1
        f=f.replace(orig,'tl.gather(terms, tl.full((1,), i, tl.int32), 0)')
    stem=f'dot_{loop}_{pick}'; fw=module(directory/(stem+'.py'),f)
    orig='from one_padded_kernel import _ordered_dot'; assert b.count(orig)==1
    bw=module(directory/(stem+'_bw.py'),b.replace(orig,f'from {stem} import _ordered_dot'))
    return fw._ar1_padded_fwd,bw._ar1_history_bwd


if __name__=='__main__':
    from one_sm90_resources import measure
    with tempfile.TemporaryDirectory() as tmp:
        os.environ.update(TRITON_CACHE_DIR=tmp+'/cache',TRITON_DUMP_PTXAS_LOG='1')
        for loop in ('unrolled','rolled'):
            for pick in ('mask','gather'):
                fw,bw=pair(Path(tmp),loop,pick)
                for k in (2,4):
                    for stage,fn,opts in [('forward',fw,dict(CHUNK_RSTD=True,ORDERED_DOT=True)),('backward',bw,dict(STATE_TILES=True,PARTIAL_MODE=2))]:
                        row=measure(fn,k,opts,stage,8); row.update(loop=loop,pick=pick); print(json.dumps(row),flush=True)
