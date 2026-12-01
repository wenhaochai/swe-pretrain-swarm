"""CPU diagnostic outside the recipe: exercise the production rank-0 train-only data path."""
import argparse
import json
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent/'recipe'))
from data import SourceDecoder, fit_copy_tokenizer, shard
from codec import CopyTikTok
from count_init import sample_pairs, factors, install


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cap', type=int, default=41_943_040)
    p.add_argument('--dim', type=int, default=768)
    a=p.parse_args()
    seed=0; torch.manual_seed(seed); torch.set_num_threads(1)
    root=Path('/data/train'); t=time.monotonic()
    src=np.memmap(root/'tokens.bin',dtype=np.uint32,mode='r')
    offsets=np.load(root/'offsets.npy',allow_pickle=False)
    dec=SourceDecoder('/data/tokenizer/tokenizer.json')
    with tempfile.TemporaryDirectory() as tmp:
        path=str(Path(tmp)/'tokenizer.json'); tok=fit_copy_tokenizer(src,offsets,dec,32768,1024,seed,slice_toks=2048,max_mb=8)
        tok.save(path); tok=CopyTikTok.load(path)
    t1=time.monotonic(); docs=shard(src,offsets,dec,tok,seed,0,8,4096,a.cap); t2=time.monotonic()
    v=tok.vocab_size; d=a.dim
    ends=np.cumsum([0]+[len(doc) for doc in docs],dtype=np.int64)
    z=sample_pairs(np.concatenate(docs),np.stack((ends[:-1],ends[1:]),axis=1),set(),v,seed+8301)
    from importlib.util import spec_from_file_location,module_from_spec
    spec=spec_from_file_location('reference',Path(__file__).resolve().parent.parent/'qwen15-directed/recipe/count_init.py'); ref=module_from_spec(spec);spec.loader.exec_module(ref)
    rows=[]
    for name,r,fn in [('small',d//16,ref.install),('spread',d//16,install),('large',d//4,ref.install)]:
        torch.manual_seed(seed); w=torch.nn.Embedding(v,d);h=torch.nn.Linear(d,v,bias=False)
        start=time.monotonic(); f=factors(z,v,r,seed+8301); cut=time.monotonic();fn(w.weight,h.weight,f,tok.special_tokens.values()); end=time.monotonic()
        rows.append(dict(arm=name,rank=r,factor_s=cut-start,install_s=end-cut));del f,w,h
    print(json.dumps(dict(dim=d,vocab=v,segments=len(docs),source_cap=a.cap,pairs=len(z),arms=rows)))


if __name__=='__main__': main()
