"""Compare the same four-worker pass+merge with only the decoder table varied."""
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent/'full-role-setup/recipe'), str(HERE.parent/'decoder-offset32'), '/task']
import train as T
from source_bytes import PackedBytes as Wide
from packed32 import PackedBytes as Guarded


def child_cpu():
    r = resource.getrusage(resource.RUSAGE_CHILDREN)
    return r.ru_utime + r.ru_stime


def phase(toks, offs, dec, codec, tagger, ids):
    with tempfile.TemporaryDirectory(dir='/dev/shm') as tmp:
        T._FUSED_SETUP_CTX = (toks, offs, dec, codec, tagger, ids, tmp)
        bounds = np.linspace(0,len(ids),5,dtype=int)
        tasks = [(i,int(a),int(b)) for i,(a,b) in enumerate(zip(bounds,bounds[1:]))]
        paths = [Path(tmp)/'merged.u16',Path(tmp)/'merged_cats.u8']
        try:
            start = time.perf_counter(); cpu = child_cpu()
            with mp.get_context('fork').Pool(4) as pool:
                rows = pool.map(T._fused_worker_pass1,tasks)
                lengths = [int(r[1].sum()) for r in rows]; total = sum(lengths)
                for p,size in zip(paths,(2,1)):
                    with p.open('wb') as f: f.truncate(total*size)
                starts = np.cumsum([0]+lengths[:-1])
                pool.map(T._fused_worker_merge,[(i,int(starts[i]),lengths[i],tmp) for i in range(4)])
            wall = time.perf_counter()-start; cpu = child_cpu()-cpu
        finally:
            T._FUSED_SETUP_CTX = None
        hashes = []
        for path in paths:
            with path.open('rb') as f: hashes.append(hashlib.file_digest(f,'sha256').hexdigest())
        for i in (1,2,3): hashes.append(hashlib.sha256(np.concatenate([r[i] for r in rows]).tobytes()).hexdigest())
        names = [v for r in rows for v in r[4]]
        return dict(wall=wall,child_cpu=cpu,tokens=total,hashes=hashes),names


def main():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    toks,offs = T.load_source_tokens('/data/train'); ids = np.linspace(0,len(offs)-1,384,dtype=np.int64)
    dec = [T.SourceDecoder('/data/tokenizer/tokenizer.json') for _ in range(2)]
    for d,cls in zip(dec,(Wide,Guarded)): d.decode_pieces = cls(d.pb).text
    codec = T.fit_copy_tokenizer(toks,offs,dec[0],32768,2800,0,slice_toks=4096,max_mb=48)
    assert codec.vocab_size == 32768
    tagger = T.ToolArgsTokenTagger(codec)
    for a,b in offs[ids]:
        assert dec[0].decode_body(toks,int(a),int(b)) == dec[1].decode_body(toks,int(a),int(b))
    ref = None
    for pair in range(6):
        for arm in (pair%2,1-pair%2):
            row,names = phase(toks,offs,dec[arm],codec,tagger,ids)
            key = (row['tokens'],row['hashes'],names)
            if ref is None: ref=key
            assert key == ref
            print(json.dumps(dict(pair=pair,arm=('wide','guarded')[arm],**row)),flush=True)


if __name__=='__main__': main()
