"""Train-only byte bigram control: vary weights, not selected native-token windows."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).parent))
from probe_native_windows import Codec, assistant_spans, decode_offsets, tool_args_spans, tool_call_spans


def crop(codec, text, h):
    ids = codec.tok.encode(text,add_special_tokens=False).ids
    if len(ids)<32768:
        return None
    off = decode_offsets(codec,ids,text)
    assert off is not None
    # Do not cut an incrementally decoded Unicode group in half at either edge.
    edges = np.r_[True,off[:-1,1]==off[1:,0],True]
    starts = np.flatnonzero(edges[:-32768] & edges[32768:])
    if not len(starts):
        return None
    i = starts[int.from_bytes(h[1:9],'big')%len(starts)]
    lo,hi = off[i,0],off[i+32767,1]
    part = text[lo:hi]
    raw = part.encode()
    assert codec.detokenize(ids[i:i+32768])==part
    mask = np.zeros(len(part),dtype=bool)
    for a,b in tool_args_spans(text,tool_call_spans(text,assistant_spans(text))):
        if a<hi and b>lo:
            mask[max(lo,a)-lo:min(hi,b)-lo]=True
    byte_mask = np.repeat(mask,[len(c.encode()) for c in part])[1:]
    bs = np.frombuffer(raw,dtype=np.uint8).astype(np.int32)
    return bs[:-1]*256+bs[1:],byte_mask


def hist(keys,weights=None):
    return np.bincount(keys,weights=weights,minlength=65536).reshape(256,256)


def main():
    codec=Codec(); seen=set(); counts=[0]*4
    train=np.zeros((3,3,256,256)); probe=np.zeros((2,256,256))
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as stream:
        for line in stream:
            row=json.loads(line); repo=row.get('repo_key') or row.get('repo')
            if not repo or repo in seen:
                continue
            h=hashlib.sha256(repo.encode()).digest(); group=h[0]%4
            if counts[group]==16:
                continue
            item=crop(codec,row['text'],h)
            if item is None:
                continue
            keys,mask=item; seen.add(repo); counts[group]+=1
            if group==3:
                probe[0]+=hist(keys[mask]); probe[1]+=hist(keys[~mask])
            else:
                train[group,0]+=hist(keys)
                for arm,m in enumerate((np.roll(mask,len(mask)//2),mask),1):
                    w=1.+0.5*m
                    train[group,arm]+=hist(keys,w*(len(w)/w.sum()))
            if min(counts)==16:
                break
    assert counts==[16]*4 and np.all(probe.sum(axis=(1,2))>0)
    print(json.dumps(dict(fit_repos_per_group=16,probe_repos=16,probe_arg_bytes=int(probe[0].sum()),
                          probe_other_bytes=int(probe[1].sum()))),flush=True)
    for group,arms in enumerate(train):
        np.testing.assert_allclose(arms.sum(axis=(1,2)),arms[0].sum(),rtol=1e-10)
        for label,freq in zip(('uniform','shifted','args'),arms):
            freq=freq+0.5  # identical additive smoothing in every fit
            bits=-np.log2(freq/freq.sum(axis=1,keepdims=True))
            arg,other=(probe*bits).sum(axis=(1,2))/probe.sum(axis=(1,2))
            print(json.dumps(dict(group=group,arm=label,args_bpb=arg,other_bpb=other)),flush=True)


if __name__=='__main__':
    main()
