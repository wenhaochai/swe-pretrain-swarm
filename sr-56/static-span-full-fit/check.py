"""Measure segmentation, not model quality. One fresh process per full-budget arm."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

here = Path(__file__).resolve().parent
pair = here.parent / 'static-span-pair'
arm, data = sys.argv[1:]; data = Path(data).resolve()
manifest = json.loads((pair/'archives.json').read_text())[arm]
with tempfile.TemporaryDirectory() as td:
    root = Path(td); src = root/'source'
    subprocess.run([sys.executable, '-IB', str(pair/'build.py'), arm, str(src)], check=True, cwd=root)
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in src.iterdir()} == manifest['members']
    sys.path[:0] = [str(src), '/task']
    import train
    from nanotb import score
    from nanotb.appl import decode_offsets
    toks, offs = train.load_source_tokens(str(data/'train'))
    src_dec = train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
    seed = 56; held = set(map(int, np.random.default_rng((seed,9911)).choice(len(offs), size=min(128,len(offs)//8), replace=False)))
    class Observed:
        ranges = hashlib.sha256()
        sampled = 0
        eot_id = src_dec.eot_id
        added_contents = src_dec.added_contents
        def decode_body(self, toks, a, b):
            index = int(np.searchsorted(offs[:,0], a, side='right') - 1)
            assert index not in held and offs[index,0] <= a < b <= offs[index,1]
            self.ranges.update(f'{a}:{b};'.encode()); self.sampled += 1
            return src_dec.decode_body(toks,a,b)
    obs = Observed(); t0 = time.monotonic()
    tok = train.fit_copy_tokenizer(toks, offs, obs, 32768, 2800, seed, exclude_src_set=held, slice_toks=4096, max_mb=48., tc_frac={'control':.10,'no_repeat':0.}[arm])
    fit_s = time.monotonic()-t0
    assert tok.vocab_size == 32768
    dec = SimpleNamespace(detokenize=tok.decode)
    r = dict(sessions=0,text_bytes=0,arg_bytes=0,spans=0,tokens=0,arg_tokens=0,left_crossings=0,right_crossings=0)
    for i in sorted(held):
        text,_,_ = src_dec.decode_body(toks,*map(int,offs[i]))
        ids = tok.encode(text); assert tok.decode(ids) == text
        off = decode_offsets(dec,ids,text); assert off is not None
        spans = score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
        mask = score.model_output_mask(text,off,spans)
        r['sessions'] += 1; r['text_bytes'] += len(text.encode()); r['arg_bytes'] += score.span_bytes(text,spans); r['spans'] += len(spans)
        r['tokens'] += len(ids); r['arg_tokens'] += int(mask.sum())
        for pos, key in [(0,'left_crossings'),(1,'right_crossings')]:
            bounds = np.array([span[pos] for span in spans], dtype=np.int64)
            idx = np.searchsorted(off[:,1],bounds,side='right'); ok = idx < len(ids)
            r[key] += int(np.sum(off[idx[ok],0] < bounds[ok]))
    print(json.dumps(dict(arm=arm,fit_s=fit_s,vocab=tok.vocab_size,decoded_slices=obs.sampled,slice_digest=obs.ranges.hexdigest(),counts=r)))
