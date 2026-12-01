"""Four-worker matched pass 1 + merge on the trainer's preferred tmpfs."""
import hashlib
import importlib.util
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here/'recipe'), '/task']
import train as alt
from span_labels import paint_spans


def check_spans():
    rng=np.random.default_rng(5474)
    for _ in range(10000):
        lens=rng.integers(0,8,size=rng.integers(0,65)); last=lens.cumsum()-1
        valid=lens>0; pos=rng.integers(0,lens.sum()+1)
        expected=np.where(valid & (last<pos),3,4).astype(np.uint8); actual=expected.copy()
        for v in (5,6):
            pts=np.sort(rng.integers(pos,lens.sum()+1,size=2*rng.integers(0,5)))
            spans=list(zip(pts[::2],pts[1::2]));paint_spans(actual,last,valid,spans,v)
            for lo,hi in spans:expected[valid & (last>=lo) & (last<hi)]=v
        assert np.array_equal(actual,expected)


def main(parent):
    check_spans()
    # Register the comparison module so Pool can pickle its worker by name.
    spec=importlib.util.spec_from_file_location('parent_train',parent/'train.py')
    base=importlib.util.module_from_spec(spec); sys.modules[spec.name]=base; spec.loader.exec_module(base)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    root=Path('/data'); toks,offs=alt.load_source_tokens(root/'train')
    ids=np.linspace(0,len(offs)-1,256,dtype=np.int64)
    dec=alt.SourceDecoder(root/'tokenizer/tokenizer.json')
    codec=alt.fit_copy_tokenizer(toks,offs,dec,4096,32,5474,slice_toks=1024,max_mb=4)
    taggers=[m.ToolArgsTokenTagger(codec) for m in (base,alt)]
    _=dec.decode_body(toks,*map(int,offs[ids[0]])); _=sum(int(toks[a:b:1024].sum()) for a,b in offs[ids])
    expected=None; times=[[],[]]; tasks=[(i,i*64,(i+1)*64) for i in range(4)]
    for k in range(4):
        for arm in (k%2,1-k%2):
            m=(base,alt)[arm]
            with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
                m._FUSED_SETUP_CTX=(toks,offs,dec,codec,taggers[arm],ids,tmp)
                t=time.perf_counter()
                with mp.get_context('fork').Pool(4) as pool:
                    rows=pool.map(m._fused_worker_pass1,tasks); lengths=[int(r[1].sum()) for r in rows]
                    total=sum(lengths); starts=np.cumsum([0]+lengths[:-1])
                    paths=[Path(tmp)/'merged.u16',Path(tmp)/'merged_cats.u8']
                    for path,size in zip(paths,(2,1)):
                        with path.open('wb') as f:f.truncate(total*size)
                    pool.map(m._fused_worker_merge,[(i,int(starts[i]),lengths[i],tmp) for i in range(4)])
                times[arm].append(time.perf_counter()-t)
                h=hashlib.sha256()
                for path in paths:
                    with path.open('rb') as f:h.update(hashlib.file_digest(f,'sha256').digest())
                for i in (1,2,3):h.update(np.concatenate([r[i] for r in rows]).tobytes())
                key=(h.hexdigest(),[x for r in rows for x in r[4]])
                if expected is None:expected=key
                assert key==expected
        print('block',k,*[v[-1] for v in times],flush=True)
    print('exact tokens',total,'per-worker',lengths,'digest',key[0], 'medians',list(map(statistics.median,times)),
          'paired ratio',statistics.median(x/y for x,y in zip(*times)), flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
