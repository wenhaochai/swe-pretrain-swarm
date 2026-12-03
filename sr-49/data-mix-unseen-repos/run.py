"""Score reconstructed bigram models on later native TRAIN rows, excluding all old held repos."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-mix-bigram-proxy'
spec=importlib.util.spec_from_file_location('proxy',OLD/'run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


def main():
    old=json.loads((OLD/'results.json').read_text());root=p.d.ROOT;info=p.d.es.auto_discover_subsets(str(root));path=root/'sessions.jsonl.gz'
    native,repos,_=p.collect(info,None,path,960,1024);trained=set(repos[0]);extra=np.zeros(65536)
    for sub,w in info['weights']:
        c,r,docs=p.collect(info,sub,info['paths'][sub],864,512);trained.update(r[0]);extra+=w*c[0]/docs[0]
    by={};_,next_repos,_=p.collect(info,None,path,1984,2048,held_by_repo=by)
    keys=sorted(next_repos[1]-repos[1]);assert set(keys).isdisjoint(trained|repos[1]) and len(keys)>1
    h=np.stack([by[k] for k in keys]);n=h.sum(1);assert min(n)>0
    pn=native[0]/native[0].sum();pe=extra/extra.sum();rows=[];loss=[]
    def cost(c):
        smooth=c.reshape(256,256)+.5;return -np.log2(smooth/smooth.sum(1,keepdims=True)).ravel()
    for r in old['rows']:
        rng=np.random.default_rng(r['seed']);common=rng.multinomial(700000,pn)+rng.multinomial(150000,pe)
        hi=cost(common+rng.multinomial(150000,pe));lo=cost(common+rng.multinomial(150000,pn))
        for v,k in [(hi,'extra30'),(lo,'extra15')]:assert float((native[1]*v).sum()/native[1].sum())==r[k]
        raw=(h*(lo-hi)).sum(1);loss.append(raw);rows.append(dict(seed=r['seed'],pooled=float(raw.sum()/n.sum()),equal_repo=float((raw/n).mean())))
    raw=np.mean(loss,axis=0);ds=raw/n;loo=(raw.sum()-raw)/(n.sum()-n);agg=dict(pooled=float(raw.sum()/n.sum()),equal_repo=float(ds.mean()),improved=int((ds<0).sum()),loo_min=float(loo.min()),loo_max=float(loo.max()))
    print(json.dumps(dict(excluded_old_repos=len(next_repos[1]&repos[1]),held_repos=len(n),transitions=int(n.sum()),rows=rows,aggregate=agg,gate=all(r['pooled']<0 for r in rows) and agg['equal_repo']<0,scope='New held TRAIN repos, same fitted models. Internal argument-byte transitions, not official Dev BPB.'),indent=2))

if __name__=='__main__':main()
