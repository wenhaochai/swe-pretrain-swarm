"""Frozen learned lag gates, on versus zero, no retraining. Held TRAIN only."""
import argparse,math,sys
from pathlib import Path
import numpy as np, torch
p=argparse.ArgumentParser();p.add_argument('code',type=Path);p.add_argument('fit',type=Path);p.add_argument('panel',type=Path);a=p.parse_args()
sys.path[:0]=[str(a.code.resolve()),'/task'];from data import SourceDecoder;import model;from nanotb import bpb,score;from nanotb.appl import decode_offsets
torch.set_num_threads(1);dec=SourceDecoder('/data/tokenizer/tokenizer.json');src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32');offsets=np.load('/data/train/offsets.npy')
for seed in (0,1):
 m=model.load(a.fit/f'{seed}-1','cpu');weights=[b.lag_mix for b in m.net.blocks]; vals=[w.detach().clone() for w in weights];g=torch.cat(vals);rng=np.random.default_rng(527);bits=np.zeros(2);nbytes=0
 with torch.inference_mode():
  for i in np.load(a.panel/'eval_ids.npy'):
   lo,hi=offsets[i];hi-=int(src[hi-1]==dec.eos_id);text=b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode();ids=m.tokenize(text);spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(m,ids,text),spans));sel=np.sort(rng.choice(pos,min(len(pos),96),replace=False));nbytes+=score.span_bytes(text,spans)
   for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
    at=sel[(sel>=max(start,lo+1-int(pre)))&(sel<hi)];
    if not len(at): continue
    x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1)
    for k in (0,1):
     for w,v in zip(weights,vals): w.copy_(v) if k==0 else w.zero_()
     bits[k]+=float(bpb._bits_of(m.logits(x)[0,j],x[0,j+1]).sum())*len(pos)/len(sel)
 print(seed,'lag mean/absmean/maxabs',float(g.mean()),float(g.abs().mean()),float(g.abs().max()),'BPB on/off',bits/nbytes,flush=True)
