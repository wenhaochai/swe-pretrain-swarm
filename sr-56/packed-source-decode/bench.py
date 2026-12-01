import argparse
import hashlib
from pathlib import Path
from statistics import median
import sys
import tempfile
from time import perf_counter

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from packed_decoder import PackedDecodeMixin

p = argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('codec'); p.add_argument('--docs', type=int, default=96); p.add_argument('--seed', type=int, default=5612)
a = p.parse_args(); sys.path.insert(0, str(Path(a.source).resolve())); import train

class Packed(PackedDecodeMixin, train.SourceDecoder):
    pass

src = '/data/tokenizer/tokenizer.json'; base = train.SourceDecoder(src)
start = perf_counter(); fast = Packed(src); print('cold packed init', perf_counter()-start, flush=True)
assert fast._pieces is not None
start = perf_counter(); train.SourceDecoder(src); print('warm base init', perf_counter()-start, flush=True)
ct = train.M.CopyTikTok.load(a.codec); tag = train.ToolArgsTokenTagger(ct)
t = np.memmap('/data/train/tokens.bin', np.uint32, 'r'); offs = np.load('/data/train/offsets.npy')
docs = np.random.default_rng(a.seed).choice(len(offs), a.docs, replace=False)
# Synthetic arbitrary byte-token sequences also exercise malformed and split UTF-8.
rng = np.random.default_rng(61)
for n in (0, 1, 3, 32, 511):
    for b in ([], [base.bos_id]):
        for e in ([], [base.eos_id]):
            for _ in range(32):
                ids = np.array([*b, *rng.integers(len(base.pb), size=n), *e], np.uint32)
                assert base.decode_body(ids,0,len(ids)) == fast.decode_body(ids,0,len(ids))
for i in docs:
    assert base.decode_body(t,*offs[i]) == fast.decode_body(t,*offs[i])
print('source tokens', int((offs[docs,1]-offs[docs,0]).sum()), flush=True)
with tempfile.TemporaryDirectory() as temp:
    def run(mode,k):
        dec = (base,fast)[k]; start = perf_counter()
        if mode == 'decode':
            for i in docs:
                dec.decode_body(t,*offs[i])
            return perf_counter()-start, None
        train._FUSED_SETUP_CTX = t,offs,dec,ct,tag,docs,temp
        _, lens, ph, sh, repo = train._fused_worker_pass1((0,0,len(docs)))
        dt = perf_counter()-start
        shards = [hashlib.sha256((Path(temp)/f'{kind}_0.{ext}').read_bytes()).hexdigest() for kind,ext in [('tok','u16'),('cat','u8')]]
        return dt,(lens.tobytes(),ph.tobytes(),sh.tobytes(),repo,shards)
    for mode in ('decode','worker'):
        times = [[],[]]; ref = None
        for r in range(4):
            for k in ([0,1] if r%2==0 else [1,0]):
                dt,key = run(mode,k); times[k].append(dt)
                if ref is None: ref=key
                assert ref==key
            print(mode,r,times[0][-1], times[1][-1],flush=True)
        print(mode,'median',*map(median,times),'speedup',median(times[0])/median(times[1]),flush=True)
