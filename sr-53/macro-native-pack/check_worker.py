"""CPU-only, train-only fused worker parity and timing; all temporary shards are discarded."""
import hashlib
import importlib.util
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
import numpy as np

baseline, variant = map(Path, sys.argv[1:3])
sys.path.insert(0, str(baseline))
import train as ref
spec = importlib.util.spec_from_file_location('variant_train', variant/'train.py')
new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
src, off = ref.load_source_tokens('/data/train')
dec = ref.SourceDecoder('/data/tokenizer/tokenizer.json')
tok = ref.fit_copy_tokenizer(src, off[:512], dec, 32768, 256, 0, max_mb=4.)
tagger = ref.ToolArgsTokenTagger(tok)
ids = np.random.default_rng(5310).choice(np.arange(576,len(off)),96,replace=False)

def run(mod, selected):
    with tempfile.TemporaryDirectory() as td:
        mod._FUSED_SETUP_CTX = src, off, dec, tok, tagger, selected, td
        t0 = time.perf_counter(); wid, lens, ph, sh, repos = mod._fused_worker_pass1((0,0,len(selected))); dt = time.perf_counter()-t0
        digest = hashlib.sha256()
        for path in sorted(Path(td).iterdir()):
            with path.open('rb') as f:
                for b in iter(lambda:f.read(1<<20), b''): digest.update(b)
        for arr in (lens,ph,sh): digest.update(arr.tobytes())
        for name in repos:
            b = name.encode(); digest.update(len(b).to_bytes(8,'little')); digest.update(b)
        return dt, int(lens.sum()), digest.hexdigest()

assert tok.system_bodies
assert tok._split_system(dec.decode_body(src, *map(int,off[ids[0]]))[0])[0]
assert run(ref,ids[:8])[1:]==run(new,ids[:8])[1:]
# Exercise both the matched and fallback worker paths and all BOS/EOS combinations.
class EdgeDecoder:
    def decode_body(self, src_toks, lo, hi):
        i = int(lo)
        return cases[i // 4], bool(i & 1), bool(i & 2)

body = next(iter(tok.system_bodies)); header = ref.M.SYSTEM_HEADER
cases = ['', 'plain ∅', header + body + '<|eot_id|>', header + body + '!',
         'misplaced ' + header + body + '<|eot_id|>', header + 'unknown' + '<|eot_id|>']
saved = off, dec
off = np.arange(len(cases)*8).reshape(2,-1).T.copy(); dec = EdgeDecoder()
assert run(ref,np.arange(len(off)))[1:] == run(new,np.arange(len(off)))[1:]
off, dec = saved
times=[[],[]]; expected=None
for order in [(0,1),(1,0),(1,0),(0,1)]:
    for k in order:
        elapsed,n,out = run((ref,new)[k],ids)
        if expected is None: expected=n,out
        assert expected==(n,out)
        times[k].append(round(elapsed,4))
print('docs',len(ids),'tokens',expected[0],'all worker outputs identical; seconds [baseline,buffer]',times,'median ratio',statistics.median(times[1])/statistics.median(times[0]),flush=True)
