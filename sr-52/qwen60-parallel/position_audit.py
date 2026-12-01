"""Replay rank-disjoint TRAIN windows; track positions, not equality of text."""
import argparse
import inspect
import json
from pathlib import Path
import sys
import numpy as np


def run(data,out):
    sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
    from data import SourceDecoder,Windows,fit_copy_tokenizer,shard
    src=np.memmap(data/'train/tokens.bin',mode='r',dtype=np.uint32); off=np.load(data/'train/offsets.npy');dec=SourceDecoder(str(data/'tokenizer/tokenizer.json'))
    tok=fit_copy_tokenizer(src,off,dec,32768,1024,0,slice_toks=2048,max_mb=8)
    code=inspect.getsource(Windows); anchor='            rows.append('; assert code.count(anchor)==1
    ns={'np':np};exec(code.replace(anchor,'            self.locations.append((i,lo))\n'+anchor),ns)
    def replay(docs,seed):
        ctrl=Windows(docs,tok,seed); w=ns['Windows'](docs,tok,seed); t=4096
        inputs=[np.zeros(len(d),bool) for d in docs]; labels=[np.zeros_like(x) for x in inputs]; res=[]
        for step in range(1,1025):
            w.locations=[]; x,p=w.batch(2,t); xc,pc=ctrl.batch(2,t); assert np.array_equal(x,xc) and np.array_equal(p,pc) and len(w.locations)==2
            for j,(i,lo) in enumerate(w.locations):
                assert np.array_equal(x[j],docs[i][lo:lo+t+3]); inputs[i][lo:lo+t]=True; labels[i][lo+p[j]+1]=True
            if step in (256,1024): res.append([step,sum(np.count_nonzero(x) for x in inputs),sum(np.count_nonzero(x) for x in labels)])
        return res
    results=[]
    for cap in (8388608,33554432):
        counts=np.zeros((2,2),dtype=np.int64); segments=ids=0
        for rank in range(8):
            docs=shard(src,off,dec,tok,0,rank,8,4096,cap); segments+=len(docs);ids+=sum(map(len,docs)); a=np.array(replay(docs,701+rank));counts+=a[:,1:];del docs
            print('finished',cap,rank,flush=True)
        for step,(i,l) in zip((256,1024),counts.tolist()):
            results.append(dict(cap_per_rank=cap,steps=step,segments=segments,retokenized_ids=ids,input_draws=8*step*2*4096,unique_input_positions=i,label_draws=8*step*2*1024,unique_label_positions=l,unique_input_fraction=i/(8*step*2*4096),unique_label_fraction=l/(8*step*2*1024)));print(results[-1],flush=True)
    with out.open('x') as f: json.dump(results,f,indent=2);f.write('\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);p.add_argument('out',type=Path);run(**vars(p.parse_args()))
