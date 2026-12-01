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
from unittest.mock import patch

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here/'recipe'), '/task']
import train as alt
import shard_io


def check_writer():
    real_writev = os.writev
    def partial(fd, views):
        return real_writev(fd, [views[0][:3]])
    xs = [np.arange(n%7,dtype=np.uint16) for n in range(2100)]
    with tempfile.TemporaryFile(buffering=0) as f:
        with patch.object(shard_io,'_IOV_MAX',7), patch.object(os,'writev',partial):
            shard_io.write_arrays(f,[]); shard_io.write_arrays(f,xs)
        f.seek(0); assert f.read()==np.concatenate(xs).tobytes()
    # Time allocating and writing both full flush buffers (not generating inputs).
    xs = [np.arange(65536,dtype=np.uint16) for _ in range(64)]
    ys = [x.astype(np.uint8) for x in xs]; secs=[[],[]]; expected=None
    for k in range(8):
        for arm in (k%2,1-k%2):
            with tempfile.TemporaryFile(dir='/dev/shm',buffering=0) as f:
                start=time.perf_counter()
                for arrays in (xs,ys):
                    if arm: shard_io.write_arrays(f,arrays)
                    else: f.write(np.concatenate(arrays).tobytes())
                secs[arm].append(time.perf_counter()-start)
                f.seek(0); digest=hashlib.file_digest(f,'sha256').digest()
                if expected is None:expected=digest
                assert digest==expected
    print('12 MiB flush median seconds',list(map(statistics.median,secs)),flush=True)


def main(parent):
    check_writer()
    # Register the comparison module so Pool can pickle its worker by name.
    spec=importlib.util.spec_from_file_location('parent_train',parent/'train.py')
    base=importlib.util.module_from_spec(spec); sys.modules[spec.name]=base; spec.loader.exec_module(base)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    root=Path('/data'); toks,offs=alt.load_source_tokens(root/'train')
    ids=np.linspace(0,len(offs)-1,384,dtype=np.int64)
    dec=alt.SourceDecoder(root/'tokenizer/tokenizer.json')
    codec=alt.fit_copy_tokenizer(toks,offs,dec,4096,32,5461,slice_toks=1024,max_mb=4)
    tagger=alt.ToolArgsTokenTagger(codec)
    _=dec.decode_body(toks,*map(int,offs[ids[0]])); _=sum(int(toks[a:b:1024].sum()) for a,b in offs[ids])
    expected=None; times=[[],[]]; tasks=[(i,i*96,(i+1)*96) for i in range(4)]
    for k in range(4):
        for arm in (k%2,1-k%2):
            m=(base,alt)[arm]
            with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
                m._FUSED_SETUP_CTX=(toks,offs,dec,codec,tagger,ids,tmp)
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
