"""Paired CPU wall time of candidate extraction only; no GPU or scoring projection."""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from screen import old, new, SourceDecoder, fit_copy_tokenizer


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--report',type=Path,required=True); a=p.parse_args()
    src=Path('/data'); off=np.load(src/'train/offsets.npy'); t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r'); dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'))
    lens=off[:,1]-off[:,0]; docs=np.random.default_rng(379).choice(np.flatnonzero((lens>=2048)&(lens<=8192)),64,replace=False)
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=379,exclude_src_set=set(docs),slice_toks=2048)
    def window(i): return [tok.bos_id]+tok.encode(dec.decode_body(t,*map(int,off[i]))[0])
    mods=[old,new]; warm=window(docs[-1]); rows=[]
    for m in mods: m.candidates(warm,tok)
    for idx,doc in enumerate(docs[:16]):
        x=window(doc); row={}
        for arm in ((0,1) if idx%2==0 else (1,0)):
            start=time.perf_counter(); result=mods[arm].candidates(x,tok); elapsed=time.perf_counter()-start
            row[str(arm)]=elapsed; del result
        rows.append(row)
    x,y=[np.asarray([row[k] for row in rows]) for k in ('0','1')]; res=dict(docs=16,old_seconds=float(x.sum()),new_seconds=float(y.sum()),pooled_ratio=float(y.sum()/x.sum()),median_paired_ratio=float(np.median(y/x)),pairs=rows)
    with a.report.open('x') as f: json.dump(res,f,indent=2); f.write('\n')
    print(res)


if __name__=='__main__': main()
