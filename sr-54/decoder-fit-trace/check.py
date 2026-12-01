"""Trace actual BPE fit input slices without persisting any fitted products."""
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent


def fit(seed, arm):
    import numpy as np
    recipe = (HERE.parents[1]/'sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s', HERE.parent/'source-decode/recipe')[arm]
    sha = ('dd3470f03e2af78994e84fb503122ff09ebf54e20f07ad224d9bd2e922b2d681','93dd32d417625ff4493d167d9bfb2e3fda20ba796e620dbd977a8d602a183e4f')[arm]
    assert hashlib.sha256((recipe/'train.py').read_bytes()).hexdigest() == sha
    sys.path[:0] = [str(recipe), '/task']
    import train as T
    toks, offs = T.load_source_tokens('/data/train')
    dec = T.SourceDecoder('/data/tokenizer/tokenizer.json'); original = dec.decode_body
    trace = hashlib.sha256(); bounds = hashlib.sha256(); calls = ntoks = ns = 0
    def traced(src, lo, hi):
        nonlocal calls, ntoks, ns
        start = time.perf_counter_ns(); res = original(src, lo, hi); ns += time.perf_counter_ns()-start
        text, bos, eos = res; raw = text.encode('utf-8'); frame = struct.pack('<QQ', lo, hi)
        bounds.update(frame); trace.update(frame + struct.pack('<??Q', bos,eos,len(raw))); trace.update(raw)
        calls += 1; ntoks += hi-lo
        return res
    dec.decode_body = traced
    excluded = set(np.random.default_rng((seed,9911)).choice(len(offs),size=min(128,len(offs)//8),replace=False)) if len(offs)>=128 else set()
    with tempfile.TemporaryDirectory() as tmp:
        start = time.perf_counter()
        codec = T.fit_copy_tokenizer(toks,offs,dec,32768,2800,seed,exclude_src_set=excluded,slice_toks=4096,max_mb=48,tc_frac=.10)
        dest = Path(tmp)/'custom_tok.json'; codec.save(str(dest)); elapsed = time.perf_counter()-start
        assert calls and codec.vocab_size == 32768
        if arm:
            from source_bytes import PackedBytes
            assert isinstance(dec.decode_pieces.__self__, PackedBytes)
        print('ROW',json.dumps(dict(seed=seed, calls=calls, tokens=ntoks, bounds=bounds.hexdigest(), trace=trace.hexdigest(),
                  tokenizer=hashlib.sha256(dest.read_bytes()).hexdigest(), decode_s=ns/1e9, instrumented_fit_s=elapsed)),flush=True)


def pairs():
    for seed in (0,1):
        pair = []
        for arm in (seed,1-seed):
            out = subprocess.check_output([sys.executable,'-IB',__file__,str(seed),str(arm)],text=True,
                      env=dict(os.environ, OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false'))
            row = json.loads(next(s[4:] for s in out.splitlines() if s.startswith('ROW ')))
            print('arm',arm,row,flush=True); pair.append({k:v for k,v in row.items() if not k.endswith('_s')})
        assert pair[0] == pair[1], ('fit mismatch',seed)
        print('matched seed',seed,flush=True)


if __name__ == '__main__':
    if len(sys.argv)==1: pairs()
    else: fit(*map(int,sys.argv[1:]))
