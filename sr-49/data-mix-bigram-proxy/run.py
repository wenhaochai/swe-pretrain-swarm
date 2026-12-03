"""Fixed-count argument-internal byte bigrams; native TRAIN repo holdout, no dev access."""
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('density',HERE.parent/'data-extra-byte-density/run.py');d=importlib.util.module_from_spec(spec);spec.loader.exec_module(d)


def collect(info,sub,path,skip,n,held_by_repo=None):
    counts=np.zeros((2,65536),dtype=np.int64);repos=[set(),set()];docs=[0,0];seen=0
    for raw in itertools.islice(d.es._open_gz_lines(str(path)),skip,skip+n):
        seen+=1
        if not d.es._fast_accept_raw_line(raw,info['require_res1'],info['require_think'],info['require_tool_call']):continue
        obj=json.loads(raw);key=d.es.canon_repo_key(obj.get('repo_key') or obj.get('repo') or '');text=obj['text']
        if not key or (info['require_res1'] and obj.get('resolved') not in (1,True)) or len(text)<256:continue
        held=int(int.from_bytes(hashlib.sha256(key.encode()).digest()[:4],'big')%4==0)
        if sub is not None and held:continue
        if sub in info['strip_stub']:text=d.es._strip_trailing_empty_args_turn(text)
        if (info['require_think'] and '<think>' not in text) or (info['require_tool_call'] and '<tool_call>' not in text):continue
        chunks=[]
        for a,b in d.tool_args_spans(text,d.tool_call_spans(text,d.assistant_spans(text))):
            v=np.frombuffer(text[a:b].encode(),dtype=np.uint8).astype(np.uint16);chunks.append(v[:-1]*256+v[1:])
        if chunks:
            ids=np.concatenate(chunks);hist=np.bincount(ids,minlength=65536);counts[held]+=hist;docs[held]+=1;repos[held].add(key)
            if held and held_by_repo is not None:
                if key not in held_by_repo:held_by_repo[key]=hist
                else:held_by_repo[key]+=hist
    assert seen==n
    return counts,repos,docs


def main():
    info=d.es.auto_discover_subsets(str(d.ROOT));native,repos,docs=collect(info,None,d.ROOT/'sessions.jsonl.gz',192+768,1024)
    assert not repos[0]&repos[1] and len(repos[1])>=2
    extra=np.zeros(65536);summaries={}
    for sub,w in info['weights']:
        c,r,ds=collect(info,sub,info['paths'][sub],96+768,512);assert ds[0]>0 and not r[0]&repos[1]
        extra+=w*c[0]/ds[0];summaries[sub]=dict(eligible_docs=ds[0],transitions=int(c.sum()))
    pn=native[0]/native[0].sum();pe=extra/extra.sum();held=native[1].reshape(256,256);rows=[]
    def bits(c):
        smooth=c.reshape(256,256)+.5
        return float(-(held*np.log2(smooth/smooth.sum(1,keepdims=True))).sum()/held.sum())
    for seed in (101,202,303,404,505):
        rng=np.random.default_rng(seed);common=rng.multinomial(700000,pn)+rng.multinomial(150000,pe)
        high=common+rng.multinomial(150000,pe);low=common+rng.multinomial(150000,pn);assert high.sum()==low.sum()==1000000
        x,y=bits(high),bits(low);rows.append(dict(seed=seed,extra30=x,extra15=y,delta=y-x))
    print(json.dumps(dict(native_docs=docs,native_repos=list(map(len,repos)),native_transitions=native.sum(1).tolist(),extra=summaries,rows=rows,mean_delta=float(np.mean([r['delta'] for r in rows])),all_negative=all(r['delta']<0 for r in rows),scope='Pooled held TRAIN argument-internal next-byte cross entropy in bits/transition. Fixed transition mixtures, not row rates, no schedule or LM context. Seeds resample a common empirical panel.'),indent=2))

if __name__=='__main__':main()
