"""Compare the two GPU recipes' independent tokenizer fits on held-out train sessions.

Run once per recipe in a fresh interpreter. Do not persist either tokenizer.
"""
from pathlib import Path
import argparse
import sys
import numpy as np

ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('arm', choices=['plain', 'macro'])
arm = ap.parse_args().arm
slug = 'inkling2-unloop24-60m' if arm == 'plain' else 'inkling2-unloop24-sysmacro-60m'
root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / slug / 'recipe'))
import train as T

src, offsets = T.load_source_tokens('/data/train')
dec = T.SourceDecoder('/data/tokenizer/tokenizer.json')
rng = np.random.default_rng(5209)
held = rng.choice(len(offsets), 256, replace=False)
fit = np.ones(len(offsets), dtype=bool)
fit[held] = False
tok = T.fit_copy_tokenizer(src, offsets[fit], dec, 32768, 2800, 0)
tagger = T.ToolArgsTokenTagger(tok)
assert tagger.enabled
ids, cats = [], []
raw_bytes = 0
for i in held:
    text, bos, eos = dec.decode_body(src, *map(int, offsets[i]))
    encoded = tok.encode(text)
    assert tok.decode(encoded) == text
    raw_bytes += len(text.encode())
    seq = np.asarray(([tok.bos_id] if bos else []) + encoded + ([tok.eos_id] if eos else []), dtype=np.uint16)
    ids.append(seq)
    cats.append(tagger.tag_session_slice(seq[:len(seq)-int(eos)], 0, len(seq)))
ends = np.cumsum([0] + [len(s) for s in ids]); bounds = np.column_stack((ends[:-1], ends[1:]))
ids, cats = np.concatenate(ids), np.concatenate(cats)
_, hashes, shards, _, k = T.compute_prompt_hashes_and_shards(ids, bounds, tagger, 16, 1000)
mask = (cats == 6) | (cats == 7)
print(arm, 'full', 'text_bytes', raw_bytes, 'tokens', len(ids), 'arg_tokens', mask.sum(),
      'arg_bytes', tok.pb_lens[ids[mask]].sum(), 'vocab', tok.vocab_size,
      'macros', len(getattr(tok, 'system_bodies', {})), flush=True)
for size in (16384, 32768):
    slots = arg_bytes = arg_tokens = 0
    for epoch in range(8):
        bins, _, _ = T.pack_epoch_sharded_bins(bounds, size, shards, k, None, hashes, True, 128, epoch)
        slots += size * len(bins)
        for segs in bins:
            rows = T.assemble_and_tag_bin_fast(ids, cats, segs, size, tok.bos_id, tok.eos_id)
            tgt, cat, valid = T.build_dense_targets(*(x[None, :] for x in rows), tok.eos_id)
            mask = valid & ((cat == 6) | (cat == 7))
            arg_tokens += int(mask.sum())
            arg_bytes += int(tok.pb_lens[tgt[mask]].sum())
    print(arm, size, 'slots', slots, 'arg_tokens', arg_tokens, 'arg_bytes', arg_bytes,
          'bytes_per_slot', f'{arg_bytes / slots:.8f}', flush=True)
