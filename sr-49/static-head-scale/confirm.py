"""Score six frozen models on a second repository-disjoint TRAIN panel; do not fit anything."""
import argparse, gzip, hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch


def select(score):
    off=np.load('/data/train/offsets.npy',allow_pickle=False,mmap_mode='r'); excluded=set(); excluded_tasks=set(); prior=set(); prior_tasks=set(); old=set(); choices=[]
    with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            if i>=6144: break
            doc=json.loads(line); repo=doc.get('repo_key') or doc.get('repo'); task=doc.get('instance_id') or doc.get('id')
            if i<2048: excluded.add(repo); excluded_tasks.add(task)
            if i<512: prior.add(repo); prior_tasks.add(task); continue
            if not repo or not task or doc.get('resolved')!=1: continue
            if not 1024<=off[i,1]-off[i,0]<=24000: continue
            if i<2048 and (len(old)==24 or repo in prior or task in prior_tasks): continue
            if i>=2048 and (repo in excluded or task in excluded_tasks): continue
            t=doc['text']; spans=score.tool_args_spans(t,score.tool_call_spans(t,score.assistant_spans(t))); nb=score.span_bytes(t,spans)
            if nb<128: continue
            if i<2048:
                old.add((repo,task)); prior.add(repo); prior_tasks.add(task); continue
            key=hashlib.sha256(f'sr49-confirm-1\0{repo}\0{task}\0{i}'.encode()).digest()
            choices.append((key,repo,task,t,spans,nb))
    assert len(old)==24
    repos=set(); tasks=set(); panel=[]
    for _,r,k,t,spans,nb in sorted(choices,key=lambda c:c[0]):
        if r not in repos and k not in tasks:
            repos.add(r); tasks.add(k); panel.append((t,spans,nb))
            if len(panel)==32: break
    assert len(panel)==32 and repos.isdisjoint(excluded|prior) and tasks.isdisjoint(excluded_tasks|prior_tasks)
    return panel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('gain_run','static_run','output'): p.add_argument(key,type=Path)
    a=p.parse_args(); sys.path[:0]=[str(a.gain_run/'1'),'/task']; torch.set_num_threads(1)
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    texts=select(score); out=[]
    for seed in (0,1):
        arms=((a.gain_run/'0',a.gain_run/'checkpoints'/f'{seed}-0'),(a.static_run/'static',a.static_run/'checkpoints'/f'{seed}-1'),(a.gain_run/'1',a.gain_run/'checkpoints'/f'{seed}-1'))
        nets=[]; codecs=[]
        for i,(code,path) in enumerate(arms):
            spec=importlib.util.spec_from_file_location(f'arm{i}',code/'model.py'); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            nets.append(mod.load(path,'cpu')); codecs.append((path/'tokenizer.json').read_bytes())
        assert len(set(codecs))==1; m=nets[0]; rows=[]; n=0
        for t,spans,nb in texts:
            ids=m.tokenize(t); assert m.detokenize(ids)==t
            pos=np.flatnonzero(score.model_output_mask(t,decode_offsets(m,ids,t),spans)); bits=np.zeros(3); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                at=pos[(pos>=max(start,lo+1-int(pre)))&(pos<hi)]
                if not len(at): continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.tensor(at-lo+int(pre)-1)
                for i,net in enumerate(nets): bits[i]+=bpb._bits_of(net.logits(x)[0,j],x[0,j+1]).sum()
                seen+=len(at)
            assert seen==len(pos) and seen>0; rows.append([nb,*bits]); n+=seen
        b=np.array(rows); total=b.sum(0); means=total[1:]/total[0]; sampled=b[np.random.default_rng(49).integers(len(b),size=(5000,len(b)))].sum(1); boot=sampled[:,1:]/sampled[:,:1]
        rec=dict(seed=seed,repos=len(b),targets=n,argument_bytes=int(total[0]),bpb=dict(zip(('ungated','static','dynamic'),means.tolist())),contrasts={})
        for i,name in ((1,'static_minus_dynamic'),(0,'ungated_minus_dynamic')):
            rec['contrasts'][name]=dict(delta=float(means[i]-means[2]),dynamic_wins=int((b[:,3]<b[:,i+1]).sum()),interval=np.quantile(boot[:,i]-boot[:,2],[.025,.975]).tolist())
        out.append(rec);print(rec,flush=True)
    with a.output.open('x') as f: json.dump(out,f,indent=2);f.write('\n')


if __name__=='__main__': main()
