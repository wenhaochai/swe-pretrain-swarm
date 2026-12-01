"""Matched train-only 128-context hybrid transfer evaluation, no fitted artifact export."""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

ap=argparse.ArgumentParser()
ap.add_argument('src',type=Path);ap.add_argument('spelling',type=Path);ap.add_argument('directed',type=Path);ap.add_argument('fit',type=Path);ap.add_argument('sessions',type=Path)
a=ap.parse_args(); assert sys.flags.isolated and a.sessions.resolve()==Path('/data/train/sessions.jsonl.gz');sys.path.insert(0,str(a.src.resolve()));import train
M=train.M;torch.set_num_threads(1)
assert (a.spelling/'custom_tok.json').read_bytes()==(a.directed/'custom_tok.json').read_bytes()
fitted=set(); ids=set(); hashes=set()
with gzip.open(a.fit,'rt') as f:
    for line in f:
        row=json.loads(line);fitted.add(row['repo_key']);ids.add(row['id']);hashes.add(hashlib.sha256(row['text'].encode()).digest())
ws=[M.load(str(ck),torch.device('cpu')) for ck in (a.spelling,a.directed)]; tok=ws[0].tok; tag=train.ToolArgsTokenTagger(tok); assert tag.enabled and ws[0].context==ws[1].context==128
plan=hashlib.sha256();bs=[];loss=[];rng=np.random.default_rng(12490)
with torch.inference_mode(),gzip.open(a.sessions,'rt') as f:
    for j,line in enumerate(f):
        if j<500:continue
        r=json.loads(line);text=r['text'];h=hashlib.sha256(text.encode()).digest()
        if r['repo_key'] in fitted or r['id'] in ids or h in hashes:continue
        ids.add(r['id']);hashes.add(h);z=np.array(tok.encode(text),dtype=np.int64);assert tok.decode(list(z))==text
        tag_id=tag.tag_session_slice(z,0,len(z)); m=(tag_id==6)|(tag_id==7); pos=np.flatnonzero(m); starts=np.unique((pos-1)//128*128);starts=starts[(starts>=0)&(starts+128<len(z))];
        if len(starts)==0:continue
        # Uniform eligible fixed windows, same input for both models. Full 128-token logits.
        sample=rng.choice(starts,min(32,len(starts)),replace=False); d=np.zeros(2);nbytes=0; nt=0
        for s in sorted(sample):
            ix=m[s+1:s+129];y=z[s+1:s+129][ix]; x=torch.from_numpy(z[s:s+128].copy())[None];nbytes+=int(tok.pb_lens[y].sum());nt+=len(y);plan.update(x.numpy().tobytes());plan.update(y.tobytes())
            for k,w in enumerate(ws):
                logits=w.logits(x)[0,ix].float();d[k]+=F.cross_entropy(logits,torch.from_numpy(y),reduction='none').double().sum().item()
        assert nbytes>0 and np.isfinite(d).all(); bs.append(nbytes);loss.append(d);print('eval session, targets, bytes, nll',len(bs),nt,nbytes,d,flush=True)
        if len(bs)==16:break
assert len(bs)==16
bs=np.array(bs);loss=np.array(loss);delta=loss[:,0]-loss[:,1]; ix=rng.integers(16,size=(20000,16));print('RESULT: plan hash',plan.hexdigest(),'bytes',bs.sum(),'bits/byte on sampled target-token bytes by arm',loss.sum(0)/bs.sum()/np.log(2),'saved',delta.sum()/bs.sum()/np.log(2),'CI',np.quantile(delta[ix].sum(1)/bs[ix].sum(1)/np.log(2),[.025,.975]),'wins',int((delta>0).sum()))
