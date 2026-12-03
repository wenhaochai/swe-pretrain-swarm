"""Compare native source-position overlap across two lengths. Pass pinned train panel tokenizer."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(root/'sr-50/data-inkref15-control'))
import train as tr


def reflect(seg, off, T):
    d,l,h,sf=seg
    start,end=map(int,off[d]); n=end-start; S=T//2
    if n<=T or l==start or h==end: return seg
    assert h-l==T and (l-start)%S==0
    last=(n-T+S-1)//S; w=(l-start)//S
    assert 0<w<last
    lo=start+(last-w)*S
    assert start<lo and lo+T<end
    return d,lo,lo+T,sf


for n in [15,16,17,32,33,39,40,41,80]:
    off=np.asarray([[73,73+n]]); cycle=max(1,(n-16+7)//8+1)
    native=[tr.build_eval_aligned_bins(off,16,sess_hashes=np.array([0]),epoch=e)[0][0] for e in range(cycle)]
    other=[reflect(s,off,16) for s in native]; assert sorted(native)==sorted(other)
    assert other[0]==native[0] and other[-1]==native[-1] and [reflect(s,off,16) for s in other]==native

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
args=np.isin(c,[6,7]); ref=json.loads((root/'tests/sr-50/data-tailwarm-cap/checked.json').read_text())


def masks(T,ep,mirror):
    seen=np.zeros(len(x),dtype=bool); changed=0; total=0; docs=[]
    bins=tr.build_eval_aligned_bins(off,T,sess_hashes=hashes,epoch=ep)
    for parts in bins:
        other=[reflect(s,off,T) for s in parts] if mirror else parts
        changed+=sum(a!=b for a,b in zip(parts,other)); a,b,e=tr.assemble_and_tag_bin_fast(x,c,other,T,tok.bos_id,tok.eos_id)
        y,k,v=tr.build_dense_targets(a[None],b[None],e[None],tok.eos_id); pos=0; total+=int(v.sum())
        for (d,l,h,sf),(d0,l0,h0,sf0) in zip(other,parts):
            docs.append(d); n=h-l; assert (d,n,sf)==(d0,h0-l0,sf0); assert not v[pos+n-1]
            q=slice(pos,pos+n-1); z=slice(l+1,h); valid=v[q]
            assert np.array_equal(y[q],x[z]) and np.array_equal(k[q][valid],c[z][valid]); seen[z]|=valid; pos+=n
        assert not v[pos:].any()
    assert sorted(docs)==list(range(len(off))) and int(seen.sum())==total
    return seen,changed,len(bins)*T


def count(s): return {'valid':int(s.sum()),'arg':int((s & args).sum())}

out=[]
for ep in [0,1]:
    lo,_,slots16=masks(16384,ep,False); entry={'epoch':ep,'stage16':count(lo),'slots16':slots16}
    for arm in ['control','reflect']:
        hi,changed,slots32=masks(32768,ep,arm=='reflect'); union=hi|lo; shared=hi&lo
        assert np.array_equal(union.astype(int)+shared,lo.astype(int)+hi)
        entry[arm]={'stage32':count(hi),'shared':count(shared),'union':count(union),'changed_crops':changed,'slots32':slots32}
    assert entry['control']['slots32']==entry['reflect']['slots32']; out.append(entry)
for T in ['16384','32768']:
    vv=[e['stage16'] if T=='16384' else e['control']['stage32'] for e in out]
    assert sum(v['valid'] for v in vv)==ref[T]['baseline_targets'] and sum(v['arg'] for v in vv)==ref[T]['baseline_args']
print(json.dumps(out,indent=2))
