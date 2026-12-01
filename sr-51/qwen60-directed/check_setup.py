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
    v=tok.vocab_size; d=a.dim; r=d//16
    w=torch.nn.Embedding(v,d); h=torch.nn.Linear(d,v,bias=False); torch.nn.init.normal_(w.weight,std=.02)
    left,right=w.weight[:,:r].detach().clone(),h.weight[:,:r].detach().clone()
    t3=time.monotonic(); ends=np.cumsum([0]+[len(doc) for doc in docs],dtype=np.int64)
    z=sample_pairs(np.concatenate(docs),np.stack((ends[:-1],ends[1:]),axis=1),set(),v,seed+8301)
    f=factors(z,v,r,seed+8301); assert f is not None
    install(w.weight,h.weight,f,tok.special_tokens.values()); t4=time.monotonic()
    changed=[]
    for before,after in ((left,w.weight[:,:r].detach()),(right,h.weight[:,:r].detach())):
        mask=(before!=after).any(1); assert mask.any() and not mask[list(tok.special_tokens.values())].any()
        assert torch.isfinite(after).all() and torch.allclose(before.norm(dim=1),after.norm(dim=1),rtol=1e-5,atol=1e-7)
        changed.append(int(mask.sum()))
    print(json.dumps(dict(seed=seed,cap=a.cap,dim=d,rank=r,vocab=v,segments=len(docs),ids=int(ends[-1]),sampled_pairs=len(z),changed_input_output_rows=changed,load_and_fit_s=t1-t,shard_s=t2-t1,count_and_install_cpu_s=t4-t3,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))


if __name__=='__main__': main()
