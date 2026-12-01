"""Exact frozen 768-step evaluation. Args: PRIOR HORIZON PANEL PREVIOUS_FRESH_JSON NEW_OUT."""
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch


def panel(prior,old,previous,score):
    src=Path('/data/train'); offsets=np.load(src/'offsets.npy',allow_pickle=False)
    fit=np.load(prior/'fixture/train/offsets.npy',allow_pickle=False)
    ids=np.searchsorted(offsets[:,0],fit[:,0]); assert len(set(ids))==1024 and np.array_equal(offsets[ids],fit)
    banned=set(ids)|set(np.load(old/'eval_ids.npy',allow_pickle=False))|set(json.loads(previous.read_text())['held_train_rows'])
    last=max(banned); repos=set(); tasks=set(); count=0
    with gzip.open(src/'sessions.jsonl.gz','rt') as f:
        for i,line in enumerate(f):
            if i<=last and i not in banned: continue
            row=json.loads(line); r=row.get('repo_key') or row.get('repo'); t=row['instance_id']
            if i in banned:
                repos.add(r); tasks.add(t); continue
            if not r or not t or r in repos or t in tasks: continue
            text=row['text']; spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); nb=score.span_bytes(text,spans)
            if not nb: continue
            repos.add(r); tasks.add(t); count+=1; yield i,text,spans,nb
            if count==32: return
    raise ValueError('insufficient unique repositories')


@torch.inference_mode()
def main():
    prior,horizon,old,previous,out=map(lambda p:Path(p).resolve(),sys.argv[1:]); out.mkdir()
    sys.path[:0]=[str(horizon/'rank8'),'/task']; from model import load
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(2); names=['rank8','spread8','rank32']; arms=[]
    for seed in (0,1):
        paths=[horizon/f'{seed}-{n}' for n in names]; assert len({(p/'tokenizer.json').read_bytes() for p in paths})==1
        stats=[json.loads((p/'train_stats.json').read_text()) for p in paths]; assert len({s['batch_sha256'] for s in stats})==1 and all(s['steps']==768 for s in stats)
        arms.append([load(p,'cpu') for p in paths])
    per=[[],[]]; counts=[0,0]; indices=[]; checked=set()
    for i,text,spans,nb in panel(prior,old,previous,score):
        indices.append(i)
        for seed,nets in enumerate(arms):
            m=nets[0]; ids=m.tokenize(text); assert m.detokenize(ids)==text
            mask=score.model_output_mask(text,decode_offsets(m,ids,text),spans); sums=np.zeros(3); seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),m.context-1,m.bos_id,ids[0]):
                start=max(start,lo+1-int(pre)); at=np.flatnonzero(mask[start:hi])+start
                if not len(at): continue
                x=torch.tensor(([m.bos_id] if pre else [])+ids[lo:hi])[None]; j=torch.from_numpy(at-lo+int(pre)-1); y=x[0,j+1]; seen+=len(j)
                for k,net in enumerate(nets):
                    h=net.net.hidden(x[:,:int(j[-1])+1])[0,j]; bits=np.concatenate([bpb._bits_of(net.net.head(h[a:a+64]),y[a:a+64]) for a in range(0,len(j),64)])
                    if (seed,k) not in checked:
                        reference=bpb._bits_of(net.logits(x)[0,j],y); np.testing.assert_allclose(bits,reference,atol=3e-5,rtol=0); checked.add((seed,k))
                    sums[k]+=bits.sum()
            assert seen==np.count_nonzero(mask) and seen>0; counts[seed]+=seen; per[seed].append([nb,*sums])
        print(f'finished {len(indices)}/32; cumulative scored targets: {counts}',flush=True)
    results=[]; assert len(indices)==32 and len(checked)==6
    for seed in (0,1):
        p=np.array(per[seed]); tot=p.sum(0); vals=tot[1:]/tot[0]; boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1); b=boot[:,1:]/boot[:,0,None]; contrasts={}
        for i,j in [(1,0),(2,1),(2,0)]:
            contrasts[f'{names[i]}_minus_{names[j]}']=dict(delta=float(vals[i]-vals[j]),interval=np.quantile(b[:,i]-b[:,j],[.025,.975]).tolist(),wins=int((p[:,i+1]<p[:,j+1]).sum()))
        results.append(dict(seed=seed,order=names,bpb=vals.tolist(),contrasts=contrasts,targets=counts[seed],argument_bytes=int(tot[0]),held_train_rows=indices,per_repo_bytes_and_bits=per[seed]))
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__': main()
