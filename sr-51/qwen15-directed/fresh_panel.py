"""Exact argument scoring for frozen depth pairs; no retraining or model selection.

Run reproduce.py depth first, then python -IB fresh_panel.py RESULTS OLD_PANEL SEED DEST.
"""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'),'/task']
from model import load
from nanotb import bpb, score
from nanotb.appl import decode_offsets


def panel(old):
    banned=set(range(16)) | set(map(int,np.load(old/'eval_ids.npy',allow_pickle=False)))
    repos,tasks=set(),set(); n=0
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            if i<=max(banned) and i not in banned: continue
            row=json.loads(line); repo=row.get('repo_key') or row['repo']; task=row['instance_id']
            if i in banned: repos.add(repo); tasks.add(task); continue
            if not repo or not task or repo in repos or task in tasks: continue
            text=row['text']; spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            nb=score.span_bytes(text,spans)
            if not nb: continue
            repos.add(repo); tasks.add(task); yield i,text,spans,nb
            n+=1
            if n==32: return
    raise ValueError('not enough distinct eligible repositories')


def main():
    p=argparse.ArgumentParser()
    for k in ('results','old_panel'): p.add_argument(k,type=Path)
    p.add_argument('seed',type=int); p.add_argument('dest',type=Path); a=p.parse_args()
    torch.set_num_threads(1); dirs=[a.results/f'{a.seed}-{k}' for k in (0,1)]
    assert (dirs[0]/'tokenizer.json').read_bytes()==(dirs[1]/'tokenizer.json').read_bytes()
    nets=[load(d,'cpu') for d in dirs]; m=nets[0]; per=[]; counts=[]; rows=[]
    for i,text,spans,nbytes in panel(a.old_panel):
        ids=m.tokenize(text); assert m.detokenize(ids)==text
        mask=score.model_output_mask(text,decode_offsets(m,ids,text),spans); sums=np.zeros(2); seen=0
        for lo,hi,s,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
            start=max(s,lo+1-int(pre)); at=np.flatnonzero(mask[start:hi])+start
            if not len(at): continue
            x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.from_numpy(at-lo+int(pre)-1)
            for k,net in enumerate(nets): sums[k]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
            seen+=len(at)
        assert seen==np.count_nonzero(mask) and seen>0; per.append([nbytes,*sums]); counts.append(seen); rows.append(i)
        print(f'seed {a.seed} rows {len(rows)} checked {seen} argument tokens',flush=True)
    v=np.array(per); bs=v[np.random.default_rng(51).integers(len(v),size=(10000,len(v)))].sum(1); tot=v.sum(0); scores=tot[1:]/tot[0]
    result=dict(seed=a.seed,held_train_rows=rows,argument_bytes=int(tot[0]),targets=sum(counts),bpb=scores.tolist(),delta=float(scores[1]-scores[0]),wins=int((v[:,2]<v[:,1]).sum()),repository_bootstrap_interval=np.quantile((bs[:,2]-bs[:,1])/bs[:,0],[.025,.975]).tolist(),per_repo_bytes_and_bits=per)
    with a.dest.open('x') as f: json.dump(result,f,indent=2); f.write('\n')


if __name__=='__main__': main()
