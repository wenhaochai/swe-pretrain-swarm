"""Preregistered #69b896b. Run outside an export: python -IB audit.py ARM RECIPE OUTPUT.
Export the clean recipe tree from b1240000 and plain macro from 2d8cad23 separately.
Set CUDA_VISIBLE_DEVICES='' and taskset -c ONE_CORE; use one fresh interpreter per arm.
Only primary /data/train tokens and the common source decoder are read. Output: counts, not assets.
"""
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
p.add_argument('arm', choices=('clean', 'macro'))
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

# Execute the trainer's literal MTP LUT and selector rather than reimplementing topk.
tree = ast.parse(source)
[lut_stmt] = [n for n in ast.walk(tree) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'mtp_cat_lut']
[step] = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'run_step']
[select] = [n for n in step.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'mtp_active' and ast.unparse(n.body[0]).startswith('N_loc =')]
def compiled(stmts):
    return compile(ast.Module(body=stmts, type_ignores=[]), str(recipe / 'train.py'), 'exec')
ns = dict(torch=torch, device='cpu', mtp_cap=3072, mtp_active=True, lam2_cur=.12, lam3_cur=.06)
exec(compiled([lut_stmt]), ns)
selector = compiled([select])
assert ns['mtp_cat_lut'].tolist() == [0, 0, 0, 0, 0, .5, 1, 1, 0]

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
        for ep in range(4):
            bins, bounds, costs = t.pack_epoch_sharded_bins(offs, T, shards, nsh, None, hashes, True, 128, ep, ([1024]*5+[-1])*4)
            assert all(seg[0] >= 0 for b in bins for seg in b)
            perm = t.build_serpentine_workmatched_perm(bounds, costs, B, B//8, 64, 1000, ep)
            rank_bins = perm.reshape(-1, B//8)
            eligible = np.zeros((2, 4), np.int64)
            selected = eligible.copy()
            expected = np.zeros_like(eligible, dtype=float)
            capped = [0, 0]
            for group in rank_bins:
                rows = [t.assemble_and_tag_bin_fast(tokens, labels, bins[j], T, tok.bos_id, tok.eos_id) for j in group]
                ids, cats, elig = map(np.stack, zip(*rows))
                tgt, cat, valid = t.build_dense_targets(ids, cats, elig, tok.eos_id)
                ns.update(valid=torch.from_numpy(valid), cat_idx=torch.from_numpy(cat.astype(np.int64)))
                exec(selector, ns)
                for h in (2, 3):
                    # Selector index i predicts raw target token at i+h; dense tgt already shifts once.
                    d = h-1
                    keep = np.logical_and.reduce([valid[j:j+len(valid)-d] for j in range(h)])
                    arg = keep & np.isin(cat[d:], (6, 7))
                    assert np.array_equal(arg, ns[f'w{h}_cand'].numpy() == 1)
                    ix = ns[f'idx{h}'].numpy()[ns[f'w{h}_sel'].numpy() == 1]
                    possible = np.flatnonzero(arg)
                    assert len(ix) == min(3072, len(possible)) and arg[ix].all()
                    assert np.array_equal(tgt[ix+d], ids.ravel()[ix+h])
                    def quartiles(x):
                        return np.bincount(((x+h) % T)//(T//4), minlength=4)
                    counts = quartiles(possible)
                    eligible[h-2] += counts
                    selected[h-2] += quartiles(ix)
                    # Exact mean over uniform permutations of tied top-priority args (no jitter/MC).
                    expected[h-2] += counts * (len(ix)/len(possible) if len(possible) else 0.)
                    capped[h-2] += int(len(possible) > 3072)
            assert np.allclose(expected.sum(1), selected.sum(1), rtol=0, atol=1e-7)
            result['epochs'].append(dict(panel=panel+1, T=T, epoch=ep, bins=len(bins), pad=len(perm)-len(bins),
                                         ranks=len(rank_bins), capped=capped, eligible=eligible.tolist(),
                                         selected=selected.tolist(), expected=expected.tolist()))
a.output.write_text(json.dumps(result, indent=1)+'\n')
