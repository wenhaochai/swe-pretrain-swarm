"""Check independent forked decode and eight deterministic CPU LM updates."""
import argparse
import copy
import multiprocessing as mp
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from atomic_tagger import AtomicThinkMixin
from packed_decoder import PackedDecodeMixin
p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('codec'); args=p.parse_args()
sys.path.insert(0,str(Path(args.source).resolve())); import train

class FastTag(AtomicThinkMixin,train.ToolArgsTokenTagger):
    pass

class Packed(PackedDecodeMixin,train.SourceDecoder):
    pass

src='/data/tokenizer/tokenizer.json'; ds=(train.SourceDecoder(src),Packed(src)); assert ds[1]._pieces is not None
ct=train.M.CopyTikTok.load(args.codec); tags=(train.ToolArgsTokenTagger(ct),FastTag(ct))
o=np.load('/data/train/offsets.npy'); t=np.memmap('/data/train/tokens.bin',np.uint32,'r')
docs=np.random.default_rng(607).choice(len(o),8,replace=False)
def equal_in_child(i):
    return ds[0].decode_body(t,*o[i])==ds[1].decode_body(t,*o[i])
with mp.get_context('fork').Pool(4) as pool:
    assert all(pool.map(equal_in_child,docs))
print('forked parity passed',flush=True)
torch.manual_seed(56); net=torch.nn.Sequential(torch.nn.Embedding(256,32),torch.nn.Linear(32,256)); nets=[net,copy.deepcopy(net)]
opts=[torch.optim.AdamW(f.parameters(),lr=.001) for f in nets]; w=torch.tensor([.1,.04,.28,.20,.28,.36,1.24,.96,.42]); losses=[]
for i in docs:
    pair=[]
    for d,tag,f,opt in zip(ds,tags,nets,opts):
        s,hb,he=d.decode_body(t,*o[i]); ids=np.array(([ct.bos_id] if hb else [])+ct.encode(s)); cats=tag.tag_session_slice(ids,0,len(ids)+int(he)); hits=np.flatnonzero(cats[:len(ids)]==6); lo=max(0,int(hits[0])-128) if len(hits) else 0; hi=min(len(ids),lo+512)
        v=torch.from_numpy(ids[lo:hi]%256).long(); wt=w[cats[lo+1:hi].astype(np.int64)]; ce=F.cross_entropy(f(v[:-1]),v[1:],reduction='none'); loss=(wt*ce).sum()/wt.sum(); opt.zero_grad(); loss.backward(); opt.step(); pair.append(loss.item())
    assert pair[0]==pair[1]; losses.append(pair[0]); assert all(torch.equal(x,y) for x,y in zip(nets[0].parameters(),nets[1].parameters()))
print('8 identical losses and parameter states:',losses)
