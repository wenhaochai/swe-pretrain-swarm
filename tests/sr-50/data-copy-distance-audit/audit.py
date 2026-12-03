"""Count raw token-pair matches inside the native /381 training crops. python -IB audit.py PANEL_TOK."""
import collections
import hashlib
from pathlib import Path
import sys
import json
import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'sr-50/data-inkref15-control'))
import train as tr


def prior_ends(ids):
    # For target at t, a complete nonoverlapping predecessor ends at j <= t-2.
    ids = ids.astype(np.int64)
    keys = (ids[:-1] << 16) | ids[1:]
    ends = np.full(len(ids), -1, dtype=np.int32)
    seen = {}
    for t in range(1, len(ids)):
        if t >= 3: seen[int(keys[t-3])] = t-2
        ends[t] = seen.get(int(keys[t-1]), -1)
    return ends


def local_masks(t, end, start):
    visible = end >= start+1
    return visible & (t-end <= 64), visible & (end-1 >= t-64), visible & (t-end == 64)


for gap, expected in [(63,(True,True,False)), (64,(True,False,True)), (65,(False,False,False))]:
    fixture=np.arange(90); fixture[79:81]=fixture[79-gap:81-gap]
    end=prior_ends(fixture)[80]; assert end==80-gap
    assert local_masks(80,end,end-1)==expected
    assert local_masks(80,end,end)==(False,False,False)

fixture=np.random.default_rng(50).integers(0,4,256)
for t,j in enumerate(prior_ends(fixture)):
    assert j == max((k for k in range(1,t-1) if list(fixture[k-1:k+1]) == list(fixture[t-1:t+1])),default=-1)
cache=Path(sys.argv[1]); assert hashlib.sha256(cache.read_bytes()).hexdigest()=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
tok=tr.M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok)
src, offs=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
rows=np.random.default_rng(38150).choice(len(offs),96,replace=False)
ids=[]; cats=[]; previous=[]; bounds=[0]
for row in rows:
    s,bos,eos=dec.decode_body(src,*offs[row]); assert bos and eos
    x=np.r_[tok.bos_id,tok.encode_to_numpy(s),tok.eos_id].astype(np.uint16)
    c=tag.tag_session_slice(x[:-1].astype(np.int64),0,len(x)); assert len(c)==len(x)
    ids.append(x); cats.append(c); previous.append(prior_ends(x)); bounds.append(bounds[-1]+len(x))
x=np.concatenate(ids); c=np.concatenate(cats); off=np.column_stack((bounds[:-1],bounds[1:]))
_, hashes, _, _ ,_=tr.compute_prompt_hashes_and_shards(x,off,tag,1,0)
report={}
for T in [16384,32768]:
    count=collections.Counter()
    alignment=collections.Counter()
    for ep in [0,1]:
        for segs in tr.build_eval_aligned_bins(off,T,sess_hashes=hashes,epoch=ep):
            a,b,e=tr.assemble_and_tag_bin_fast(x,c,segs,T,tok.bos_id,tok.eos_id)
            _,ct,v=tr.build_dense_targets(a[None],b[None],e[None],tok.eos_id)
            copy=np.roll(v & (ct==7),1); pos=0
            for doc,lo,hi,sf in segs:
                n=hi-lo; start=lo-off[doc,0]; idx=np.flatnonzero(copy[pos:pos+n])+start
                j=previous[doc][idx]; visible=j>=start+1
                local,strict,edge=local_masks(idx,j,start)
                count['raw_within64']+=int(local.sum())
                assert np.array_equal(strict | edge,local) and not (strict & edge).any()
                alignment['pair_wholly_in_previous64']+=int(strict.sum())
                alignment['earlier_end_exactly_64_back']+=int(edge.sum())
                count['raw_visible_beyond64']+=int((visible & ~local).sum());count['raw_only_before_crop']+=int(((j>=0) & ~visible).sum());count['no_raw_nonoverlap_prior']+=int((j<0).sum());count['native_copy_targets']+=len(idx);pos+=n
            assert not copy[pos:].any()
    assert count['native_copy_targets']==sum(v for k,v in count.items() if k!='native_copy_targets')
    assert sum(alignment.values())==count['raw_within64']
    report[T]={**count,'lookback_alignment':dict(alignment)}
print(json.dumps(report,indent=2))
