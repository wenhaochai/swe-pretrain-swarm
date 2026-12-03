"""Native tail-crop warmup-cap exposure audit. Pass the original train-only panel tokenizer."""
import collections
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root/'sr-50/data-inkref15-control'))
import train as tr


def cap(parts, off):
    return [(d,l,h,min(sf,l-int(off[d,0]))) for d,l,h,sf in parts]


# Nonzero document base, exact-fit, one-token overhang, and a larger-than-warm overhang.
for length, expected in [(16,0),(17,1),(19,3),(20,4),(21,4)]:
    off=np.array([[37,37+length]])
    parts=tr.build_eval_aligned_bins(off,16,sess_hashes=np.zeros(1,dtype=int),epoch=1)[0]
    assert parts[0][3]==(4 if length>16 else 0)
    assert cap(parts,off)[0][3]==expected

cache=Path(sys.argv[1]); assert hashlib.sha256(cache.read_bytes()).hexdigest()=='2aa59302a5ab2fb5a7c16fc770bbbdb09d28efb989302838a7c7d1aad1abf937'
tok=tr.M.CopyTikTok.load(str(cache)); tag=tr.ToolArgsTokenTagger(tok)
src,offs=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json')
rows=np.random.default_rng(38150).choice(len(offs),96,replace=False)
ids=[]; cats=[]; bounds=[0]
for row in rows:
    s,bos,eos=dec.decode_body(src,*offs[row]); assert bos and eos
    x=np.r_[tok.bos_id,tok.encode_to_numpy(s),tok.eos_id].astype(np.uint16)
    c=tag.tag_session_slice(x[:-1].astype(np.int64),0,len(x)); assert len(c)==len(x)
    ids.append(x); cats.append(c); bounds.append(bounds[-1]+len(x))
x=np.concatenate(ids); c=np.concatenate(cats); off=np.column_stack((bounds[:-1],bounds[1:]))
_,hashes,_,_,_=tr.compute_prompt_hashes_and_shards(x,off,tag,1,0)
reference=json.loads((root/'tests/sr-50/data-halfwarm-exposure/checked.json').read_text())
report={}
for T in [16384,32768]:
    old_seen=np.zeros(len(x),dtype=bool); added_seen=np.zeros_like(old_seen)
    counts=collections.Counter(); changed=set(); rotations=[]
    def batch(parts):
        a,b,e=tr.assemble_and_tag_bin_fast(x,c,parts,T,tok.bos_id,tok.eos_id)
        return a,*tr.build_dense_targets(a[None],b[None],e[None],tok.eos_id)
    for ep in [0,1]:
        before=counts.copy()
        for parts in tr.build_eval_aligned_bins(off,T,sess_hashes=hashes,epoch=ep):
            other=cap(parts,off); i,y,k,v=batch(parts); ii,yy,kk,vv=batch(other)
            assert np.array_equal(i,ii) and np.array_equal(y,yy) and vv[v].all() and np.array_equal(kk[v],k[v]); add=vv & ~v
            assert not vv[-1] and not vv[(i==tok.eos_id)|(y==tok.eos_id)].any()
            counts['bins']+=1; counts['baseline_targets']+=int(v.sum()); counts['baseline_args']+=int((v & np.isin(k,[6,7])).sum())
            counts['added_targets']+=int(add.sum()); counts['changed_bins']+=int(parts!=other)
            counts['added_synth']+=int((add & (kk==6)).sum()); counts['added_copy']+=int((add & (kk==7)).sum())
            pos=0
            for (d,l,h,sf),(_,_,_,ss) in zip(parts,other):
                if ss<sf:
                    assert h==off[d,1] and 0<l-off[d,0]<sf; changed.add(d)
                # Logits at p predict p+1. First segment token cannot be predicted across an EOS.
                n=h-l; local=slice(pos,pos+n-1); dst=slice(l+1,h)
                old_seen[dst]|=v[local]; added_seen[dst]|=add[local]; assert not vv[pos+n-1]; pos+=n
            assert not vv[pos:].any()
        rotations.append({k:counts[k]-before[k] for k in ['changed_bins','added_targets','added_synth','added_copy']})
    assert counts['baseline_targets']==reference['counts'][str(T)]['baseline_targets']
    assert counts['bins']==reference['counts'][str(T)]['bins']
    args=np.isin(c,[6,7]); fresh=added_seen & ~old_seen
    report[T]={**counts,'by_epoch':rotations,'changed_sessions':len(changed),'added_unique_positions':int(added_seen.sum()),'not_in_either_control_epoch':int(fresh.sum()),'added_unique_args':int((added_seen & args).sum()),'args_not_in_either_control_epoch':int((fresh & args).sum())}
print(json.dumps(report,indent=2))
