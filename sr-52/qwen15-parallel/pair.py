"""Fit the two recipes from scratch on a TRAIN fixture; pair targets within seed."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch


def main():
    ap=argparse.ArgumentParser()
    for k in ('control','treatment','fit','panel','out'): ap.add_argument(k,type=Path)
    ap.add_argument('--steps',type=int,default=384)
    ap.add_argument('--frozen',type=Path,help='load both arms without training')
    ap.add_argument('--all-targets',action='store_true',help='score all argument targets instead of sampling up to 96 per session')
    a=ap.parse_args(); a.out.mkdir(); sys.path[:0]=[str(a.treatment),'/task']
    from data import SourceDecoder
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1)
    dec=SourceDecoder('/data/tokenizer/tokenizer.json'); src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offsets=np.load('/data/train/offsets.npy')
    texts=[]
    for i in np.load(a.panel/'eval_ids.npy'):
        lo,hi=offsets[i]; hi-=int(src[hi-1]==dec.eos_id)
        texts.append(b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode())
    results=[]
    for seed in (0,1):
        nets=[]; rng=np.random.default_rng(527); codecs=[]; per=[]; draws=0
        for code in (a.control,a.treatment):
            dst=(a.frozen or a.out)/f'{seed}-{len(nets)}'
            if a.frozen:
                stats=json.loads((dst/'train_stats.json').read_text()); assert stats['steps']==a.steps and stats['seed']==seed and stats['input_tokens']==a.steps*256
            else: subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--data',str(a.fit),'--out',str(dst),'--seed',str(seed),'--smoke','--steps',str(a.steps)],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1'),check=True)
            spec=importlib.util.spec_from_file_location(f'arm{len(nets)}',code/'model.py'); mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);nets.append(mod.load(dst,'cpu'));codecs.append((dst/'tokenizer.json').read_bytes())
        assert codecs[0]==codecs[1]; m=nets[0]
        for text in texts:
            ids=m.tokenize(text); assert m.detokenize(ids)==text
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); nbytes=score.span_bytes(text,spans)
            mask=score.model_output_mask(text,decode_offsets(m,ids,text),spans); pos=np.flatnonzero(mask); sel=pos if a.all_targets else np.sort(rng.choice(pos,min(len(pos),96),replace=False)); sums=np.zeros(2); seen=0
            assert len(sel)>0 and nbytes>0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                left,right=np.searchsorted(sel,[max(start,lo+1-int(pre)),hi]); at=sel[left:right];
                if not len(at):continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1)
                for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
                seen+=len(at)
            assert seen==len(sel);draws+=seen;per.append([nbytes,*(sums*len(pos)/seen)])
        p=np.array(per); ix=np.random.default_rng(52).integers(len(p),size=(2000,len(p))); boot=p[ix].sum(1); total=p.sum(0); scores=total[1:]/total[0]; results.append(dict(all_targets=a.all_targets,seed=seed,steps=a.steps,input_tokens=a.steps*256,repos=len(p),bytes=int(total[0]),draws=draws,bpb=scores.tolist(),delta=float(scores[1]-scores[0]),wins=int((p[:,2]<p[:,1]).sum()),interval=np.quantile((boot[:,2]-boot[:,1])/boot[:,0],[.025,.975]).tolist()));print(results[-1],flush=True)
    (a.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')

if __name__=='__main__': main()
