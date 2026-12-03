"""Train-only descriptive native exposure; no model fits. Pass the panel tokenizer path."""
import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[3]
control = root / 'sr-50/data-inkref15-control'
sys.path.insert(0, str(control))
import train as tr

cache = Path(sys.argv[1])
assert hashlib.sha256(cache.read_bytes()).hexdigest() == '2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
tok = tr.M.CopyTikTok.load(str(cache)); tag = tr.ToolArgsTokenTagger(tok)
src, offs = tr.load_source_tokens('/data/train'); dec = tr.SourceDecoder('/data/tokenizer/tokenizer.json')
rows = np.random.default_rng(38150).choice(len(offs), 96, replace=False)
ids, cats, bounds = [], [], [0]
for row in rows:
    s, bos, eos = dec.decode_body(src, *offs[row]); assert bos and eos
    x = np.r_[tok.bos_id, tok.encode_to_numpy(s), tok.eos_id].astype(np.uint16)
    c = tag.tag_session_slice(x[:-1].astype(np.int64), 0, len(x)); assert len(c)==len(x)
    ids.append(x); cats.append(c); bounds.append(bounds[-1]+len(x))
x = np.concatenate(ids); c = np.concatenate(cats); off = np.column_stack((bounds[:-1], bounds[1:]))
_, hashes, _, _, _ = tr.compute_prompt_hashes_and_shards(x, off, tag, 1, 0)
report = {}
for T in [16384, 32768]:
    counts = collections.Counter()
    for ep in [0, 1]:
        bins = tr.build_eval_aligned_bins(off,T,sess_hashes=hashes,epoch=ep)
        for segs in bins:
            halves = [(i,l,h,s//2) for i,l,h,s in segs]
            def batch(parts):
                a,b,e=tr.assemble_and_tag_bin_fast(x,c,parts,T,tok.bos_id,tok.eos_id)
                return (a,*tr.build_dense_targets(a[None],b[None],e[None],tok.eos_id))
            i,y,k,v=batch(segs); ii,yy,kk,vv=batch(halves)
            assert np.array_equal(i,ii) and np.array_equal(y,yy) and (vv[v]).all() and np.array_equal(kk[v],k[v])
            assert not vv[-1] and not vv[(i==tok.eos_id)|(y==tok.eos_id)].any()
            add=vv & ~v
            counts['bins']+=1; counts['bins_changed']+=int(add.any()); counts['baseline_targets']+=int(v.sum()); counts['added_targets']+=int(add.sum())
            for role in range(9): counts[f'added_cat{role}']+=int(np.sum(add & (kk==role)))
            for h in [2,3]:
                def candidates(m,cat):
                    w=np.lib.stride_tricks.sliding_window_view(m,h)
                    return w.all(axis=1) & np.isin(cat[h-1:],[5,6,7])
                old=candidates(v,k); new=candidates(vv,kk); assert new[old].all()
                counts[f'additional_mtp{h}_eligible_pre_topk']+=int(np.count_nonzero(new & ~old))
    assert sum(counts[f'added_cat{role}'] for role in range(9))==counts['added_targets']
    report[T]=dict(counts)
print(json.dumps({'native_sessions':len(rows),'epochs':[0,1],'counts':report,'model_updates':0},indent=2))
