"""Descriptive rank-0 replay. Retokenized data and counts live only in memory."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from data import SourceDecoder, fit_copy_tokenizer, shard, Windows

root = Path(sys.argv[2])
src = np.memmap(root/'train/tokens.bin', np.uint32, 'r')
offsets = np.load(root/'train/offsets.npy', allow_pickle=False)
dec = SourceDecoder(str(root/'tokenizer/tokenizer.json'))
tok = fit_copy_tokenizer(src, offsets, dec, 32768, 1024, 0, slice_toks=2048, max_mb=8)
docs = shard(src, offsets, dec, tok, 0, 0, 8, 4096, 8_388_608)
windows = Windows(docs, tok, 701)
# Replace contents with globally unique position IDs AFTER constructing marker indices.
# Windows uses array values only for the returned rows; selection reads cached spans.
starts = np.cumsum([0]+[len(d) for d in docs])
windows.docs = [np.arange(a,b,dtype=np.int64) for a,b in zip(starts,starts[1:])]
context = np.zeros(starts[-1], bool)
target = context.copy()
touched = set()
for _ in range(512):
    rows, picks = windows.batch(2,4096)
    context[rows[:,:4096]] = True
    target[rows[np.arange(2)[:,None],picks+1]] = True
    touched.update(np.searchsorted(starts[1:], rows[:,0], side='right').tolist())
print(json.dumps(dict(rank=0,batches=512,eligible_docs=len(docs),eligible_positions=int(starts[-1]),
                      docs_with_call_end=sum(bool(len(e)) for _,e in windows.spans),
                      sampled_docs=len(touched),input_presentations=512*2*4096,
                      unique_inputs=int(context.sum()),main_ce_presentations=512*2*1024,
                      unique_main_ce_targets=int(target.sum())),indent=2))
