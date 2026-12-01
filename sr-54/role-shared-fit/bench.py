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
sys.path[:0] = [str(here.parent/'full-role-setup/recipe'), '/task']
import train as alt


def label_pairs(toks, offs, ids, dec, codec, taggers):
    elapsed = [0, 0]
    count = 0
    wins = 0
    for k, doc in enumerate(ids[::8]):
        text, bos, eos = dec.decode_body(toks, *map(int, offs[doc]))
        body = codec.encode(text) if text else []
        arr = np.asarray(([codec.bos_id] if bos else []) + body, dtype=np.int64)
        n = len(arr) + int(eos)
        cats = [None, None]
        ns = [0, 0]
        for arm in (k % 2, 1 - k % 2):
            start = time.process_time_ns()
            cats[arm] = taggers[arm].tag_session_slice(arr, 0, n)
            ns[arm] = time.process_time_ns() - start
            elapsed[arm] += ns[arm]
        assert len(cats[0]) == n and np.array_equal(*cats)
        wins += ns[1] < ns[0]
        count += n
    print('label-only CPU seconds', [v/1e9 for v in elapsed], 'tokens', count,
          'candidate wins', wins, 'of', len(ids[::8]), flush=True)


def main(parent):
    # Register the comparison module so Pool can pickle its worker by name.
    spec=importlib.util.spec_from_file_location('parent_train',parent/'train.py')
    base=importlib.util.module_from_spec(spec); sys.modules[spec.name]=base; spec.loader.exec_module(base)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    root=Path('/data'); toks,offs=alt.load_source_tokens(root/'train')
    ids=np.linspace(0,len(offs)-1,800,dtype=np.int64)
    dec=alt.SourceDecoder(root/'tokenizer/tokenizer.json')
    codec=alt.fit_copy_tokenizer(toks,offs,dec,32768,2800,0,slice_toks=4096,max_mb=48)
    assert codec.vocab_size == 32768
    taggers=[m.ToolArgsTokenTagger(codec) for m in (base,alt)]
    label_pairs(toks, offs, ids, dec, codec, taggers)
    _=dec.decode_body(toks,*map(int,offs[ids[0]])); _=sum(int(toks[a:b:1024].sum()) for a,b in offs[ids])
    expected=None; times=[[],[]]; tasks=[(i,i*200,(i+1)*200) for i in range(4)]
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


if __name__=='__main__':main(here.parent/'source-decode/recipe')
