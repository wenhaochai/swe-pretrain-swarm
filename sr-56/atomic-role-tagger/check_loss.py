"""Compare deterministic optimizer steps with reference and replacement labels."""
import argparse,sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from atomic_tagger import AtomicThinkMixin

p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('codec');a=p.parse_args();sys.path.insert(0,str(Path(a.source).resolve()));import train
class Fast(AtomicThinkMixin,train.ToolArgsTokenTagger):pass
ct=train.M.CopyTikTok.load(a.codec);src=train.SourceDecoder('/data/tokenizer/tokenizer.json');o=np.load('/data/train/offsets.npy');t=np.memmap('/data/train/tokens.bin',np.uint32,'r'); tags=[train.ToolArgsTokenTagger(ct), Fast(ct)];w=torch.tensor([.1,.04,.28,.20,.28,.36,1.24,.96,.42]);torch.manual_seed(56);net=torch.nn.Sequential(torch.nn.Embedding(256,32),torch.nn.Linear(32,256));import copy
nets=[net,copy.deepcopy(net)];opts=[torch.optim.AdamW(x.parameters(),lr=.001) for x in nets];losses=[]
for j in np.random.default_rng(60).choice(len(o),8,replace=False):
    text,_,_=src.decode_body(t,*o[j]);y=np.asarray(ct.encode(text)); labs=[z.tag_session_slice(y,0,len(y)) for z in tags];hits=np.flatnonzero(labs[0]==6);pos=int(hits[0]) if len(hits) else 1;lo=max(0,pos-128);hi=min(len(y),lo+512);v=torch.from_numpy(y[lo:hi]%256).long();pair=[]
    for f,opt,labels in zip(nets,opts,labs):
        weights=w[torch.from_numpy(labels[lo+1:hi].astype(np.int64))];ls=F.cross_entropy(f(v[:-1]),v[1:],reduction='none');loss=(ls*weights).sum()/weights.sum();opt.zero_grad();loss.backward();opt.step();pair.append(loss.item())
    assert pair[0]==pair[1];losses.append(pair[0]);assert all(torch.equal(x,z) for x,z in zip(nets[0].parameters(),nets[1].parameters()))
print('8 equal optimization steps; loss and weights bitwise equal;',losses)
