"""Replay macro packing at epoch zero; measure within-role weight dispersion."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'RAYON_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ.update(TOKENIZERS_PARALLELISM='false', CUDA_VISIBLE_DEVICES='')
import numpy as np
import torch

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('arm', choices=('macro',))
p.add_argument('recipe', type=Path)
p.add_argument('output', type=Path)
a = p.parse_args()
recipe = a.recipe.resolve()
source = (recipe / 'train.py').read_bytes()
digest = hashlib.sha256(source).hexdigest()
assert digest == {'clean': '4da3639bef800ab1edb16b62e8b13e34e97ca7e4f0c4c50b2654b931c0e5a8c4',
                  'macro': '9f04367749c2b95fa01daaa42fa7960065d27278fd5d566a64d02ee5b81dbab9'}[a.arm]
sys.path.insert(0, str(recipe))
import train as t

src, off = t.load_source_tokens('/data/train')
dec = t.SourceDecoder('/data/tokenizer/tokenizer.json')
held = np.random.default_rng(52104).choice(len(off), 128, replace=False)
fit = np.ones(len(off), dtype=bool)
fit[held] = False
tok = t.fit_copy_tokenizer(src, off[fit], dec, 32768, 2800, 0)
tagger = t.ToolArgsTokenTagger(tok)
assert tagger.enabled
result = dict(arm=a.arm, train_sha256=digest, torch=str(torch.__version__), numpy=np.__version__,
              vocabulary=tok.vocab_size, macros=len(getattr(tok, 'system_bodies', {})), epochs=[])
for panel, indices in enumerate(held.reshape(2, 64)):
    chunks, tags = [], []
    for i in indices:
        text, bos, eos = dec.decode_body(src, *map(int, off[i]))
        body = tok.encode(text)
        assert tok.decode(body) == text
        x = np.asarray(([tok.bos_id] if bos else []) + body + ([tok.eos_id] if eos else []), dtype=np.uint16)
        chunks.append(x)
        tags.append(tagger.tag_session_slice(x[:len(x)-int(x[-1] == tok.eos_id)].astype(np.int64), 0, len(x)))
    edge = np.cumsum([0]+list(map(len, chunks)))
    offs = np.column_stack((edge[:-1], edge[1:]))
    tokens, labels = np.concatenate(chunks), np.concatenate(tags)
    _, hashes, shards, _, nsh = t.compute_prompt_hashes_and_shards(tokens, offs, tagger, 16, 1000)
    for T, B in [(16384, 16), (32768, 8)]:
        for ep in (0,):
            bins, bounds, costs = t.pack_epoch_sharded_bins(offs, T, shards, nsh, None, hashes, True, 128, ep, ([1024]*5+[-1])*4)
            assert all(seg[0] >= 0 for b in bins for seg in b)
            perm = t.build_serpentine_workmatched_perm(bounds, costs, B, B//8, 64, 1000, ep)
            rank_bins = perm.reshape(-1, B//8)
            count = variable = 0
            squared = maximum = 0.
            for group in rank_bins:
                rows = [t.assemble_and_tag_bin_fast(tokens, labels, bins[j], T, tok.bos_id, tok.eos_id) for j in group]
                ids,cats,elig = map(np.stack,zip(*rows))
                _,cat,valid = t.build_dense_targets(ids,cats,elig,tok.eos_id)
                for role,keep in zip(cat.reshape(ids.shape),valid.reshape(ids.shape)):
                    arg = keep & np.isin(role,[6,7])
                    edges = np.flatnonzero(np.diff(np.r_[False,arg,False]))
                    lengths = edges[1::2]-edges[::2]
                    if not len(lengths): continue
                    v = np.repeat(1/np.sqrt(lengths),lengths)
                    v /= v.mean(); count += len(v)
                    maximum = max(maximum,float(v.max()))
                    for k in (6,7):
                        subset = v[role[arg]==k]
                        if len(subset) and np.ptp(subset)>0:
                            variable += len(subset)
                            squared += float(np.square(subset-subset.mean()).sum())
            assert 0 < count and 0 <= variable <= count
            entry = dict(panel=panel+1,T=T,epoch=ep,eligible=count,variable=variable,
                         fraction=variable/count,within_role_rms=(squared/count)**0.5,max_weight=maximum)
            result['epochs'].append(entry)
            print(entry,flush=True)
a.output.write_text(json.dumps(result,indent=1)+'\n')
