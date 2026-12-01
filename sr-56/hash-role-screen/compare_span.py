"""Compare the optional Arrow implementation with its own exact NumPy fallback."""
import argparse
from statistics import median
import sys
from pathlib import Path
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import atomic_tagger as module

p = argparse.ArgumentParser()
p.add_argument('source'); p.add_argument('codec'); args = p.parse_args()
sys.path.insert(0, str(Path(args.source).resolve()))
import train

class Tag(module.AtomicThinkMixin, train.ToolArgsTokenTagger):
    pass

arrow = module.pc
assert arrow is not None
codec = train.M.CopyTikTok.load(args.codec)
tag = Tag(codec)
source = train.SourceDecoder('/data/tokenizer/tokenizer.json')
offsets = np.load('/data/train/offsets.npy'); data = np.memmap('/data/train/tokens.bin', np.uint32, 'r')
samples = []
for i in np.random.default_rng(9056).choice(len(offsets), 256, replace=False):
    text, bos, eos = source.decode_body(data, *offsets[i])
    samples.append(np.asarray(([codec.bos_id] if bos else []) + codec.encode(text), dtype=np.int64))
times = [[], []]
for r in range(6):
    outputs = {}
    for k in ((0, 1) if r % 2 == 0 else (1, 0)):
        module.pc = (None, arrow)[k]
        start = time.perf_counter()
        outputs[k] = [tag.tag_session_slice(y, 0, len(y)+1) for y in samples]
        times[k].append(time.perf_counter()-start)
    assert all(np.array_equal(x,y) for x,y in zip(outputs[0],outputs[1]))
    print(r, times[0][-1], times[1][-1], flush=True)
print('docs', len(samples), 'tokens', sum(map(len,samples)), 'median numpy, arrow', *map(median,times), 'speedup', median(times[0])/median(times[1]), flush=True)
