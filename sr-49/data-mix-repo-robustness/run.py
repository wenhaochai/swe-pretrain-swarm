"""Reaggregate the paired proxy by held TRAIN repository. No source identifiers saved."""
import importlib.util
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-mix-bigram-proxy'
spec=importlib.util.spec_from_file_location('proxy',OLD/'run.py');p=importlib.util.module_from_spec(spec);spec.loader.exec_module(p)


def main():
    old=json.loads((OLD/'results.json').read_text());root=p.d.ROOT;info=p.d.es.auto_discover_subsets(str(root));by={}
    native,repos,docs=p.collect(info,None,root/'sessions.jsonl.gz',960,1024,held_by_repo=by)
    h=np.stack([by[k] for k in sorted(by)]);n=h.sum(axis=1);assert np.array_equal(h.sum(axis=0),native[1]) and np.all(n>0) and len(n)==old['native_repos'][1]
    extra=np.zeros(65536)
    for sub,w in info['weights']:
        c,r,ds=p.collect(info,sub,info['paths'][sub],864,512);assert not r[0]&repos[1];extra+=w*c[0]/ds[0]
    pn=native[0]/native[0].sum();pe=extra/extra.sum();rows=[];loss=[];total=int(n.sum());largest=int(n.argmax())
    def costs(x):
        a=x.reshape(256,256)+.5;return -np.log2(a/a.sum(1,keepdims=True)).ravel()
    for r in old['rows']:
        rng=np.random.default_rng(r['seed']);common=rng.multinomial(700000,pn)+rng.multinomial(150000,pe)
        hi=costs(common+rng.multinomial(150000,pe));lo=costs(common+rng.multinomial(150000,pn))
        for v,k in [(hi,'extra30'),(lo,'extra15')]:assert float((native[1]*v).sum()/total)==r[k]
        raw=(h*(lo-hi)).sum(1);loss.append(raw);ds=raw/n;loo=(raw.sum()-raw)/(total-n)
        rows.append(dict(seed=r['seed'],equal_repo=float(ds.mean()),improved=int((ds<0).sum()),worst_loo=float(loo.max())))
    raw=np.mean(loss,axis=0);ds=raw/n;loo=(raw.sum()-raw)/(total-n);aggregate=dict(equal_repo=float(ds.mean()),pooled=float(raw.sum()/total),improved=int((ds<0).sum()),median=float(np.median(ds)),loo_min=float(loo.min()),loo_max=float(loo.max()),without_largest=float(loo[largest]),largest_fraction=float(n[largest]/total))
    print(json.dumps(dict(held_repos=len(n),transitions=total,rows=rows,aggregate=aggregate,scope='Five paired fits on one TRAIN panel; repo means weight each repo equally, LOO recomputes pooled loss without refitting.'),indent=2))

if __name__=='__main__':main()
