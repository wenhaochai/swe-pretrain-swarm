"""Audit real paired loss differences by trajectory position at matched sampled cost.

Only local from-scratch research checkpoints are allowed. Run python -I rank.py
COMPARE_SOURCE_DIR WINDOW_PPS_SOURCE_DIR CHECKPOINT_DIR NEW_RESULT_JSON.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys

if len(sys.argv)!=5: raise SystemExit(__doc__)
comp,pps,ckpt,dest=map(Path,sys.argv[1:]);sys.path[:0]=[str(comp),str(pps)]
import compare as c
from window_pps import sample
import numpy as np
import torch
import torch.nn.functional as F


def main():
    orig=json.loads((ckpt/'aggregate.json').read_text())
    assert hashlib.sha256((comp/'compare.py').read_bytes()).hexdigest()==orig['script_sha256']
    # Reconstruct the original main-only tokenizer and holdout; extras do not enter either.
    main=list(c.read(c.ROOT,112));held_hash={h for k,h,t in main if k and c.held(k)}; seen=set(held_hash);repos=set();eval_hash=set();fit=[];ev=[]
    for k,h,t in main:
        if not k: continue
        if c.held(k):
            if len(ev)<12 and k not in repos and h not in eval_hash: ev.append((k,h,t));repos.add(k);eval_hash.add(h)
        elif h not in seen: fit.append((k,h,t));seen.add(h)
    vocab=c.vocabulary(fit); assert c.digest(b''.join(bytes([len(p)])+p for p in vocab))==orig['data']['vocab_hash'];assert not repos & {k for k,_,_ in fit}
    names=[(s,a) for s in c.SEEDS for a in ('main_only','mixed')]; nets=[]
    for seed,arm in names:
        model=c.Model(orig['data']['vocab_size']);model.load_state_dict(torch.load(ckpt/f'{seed}-{arm}.pt',map_location='cpu',weights_only=True));nets.append(model.eval())
    rows=[];den=0
    with torch.inference_mode():
        for doc in ev:
            x,y,meta=c.evaldata([doc],vocab); den+=meta['arg_bytes'];ids,ends=c.encode(doc[2],vocab);byte_mask=np.zeros(len(doc[2].encode()),bool);old=pos=0
            for a,b in c.tool_args_spans(doc[2],c.calls(doc[2])):
                pos+=len(doc[2][old:a].encode());n=len(doc[2][a:b].encode());byte_mask[pos:pos+n]=1;pos+=n;old=b
            target_idx=np.flatnonzero(byte_mask[ends-1]); in_window=y[y!=-100].numpy();assert np.array_equal(ids[target_idx],in_window)
            # Each target is assigned to the first 32K half-stride window that would score it;
            # network context remains 128. Only the sampling geometry is being compared.
            group=np.maximum(0,(target_idx-32768)//16384+1); count=np.bincount(group); loss=[]
            for net in nets:
                pieces=[]
                for xx,yy in zip(x.split(16),y.split(16)):
                    z=net(xx); mask=yy!=-100;pieces.append(F.cross_entropy(z[mask],yy[mask],reduction='none').double().numpy()/math.log(2))
                loss.append(np.bincount(group,weights=np.concatenate(pieces),minlength=len(count)))
            rows.append(np.column_stack([count,*loss]))
    assert den==orig['eval']['arg_bytes']
    full=sum(r[:,1:].sum(0) for r in rows)/den
    for j,(seed,arm) in enumerate(names): assert abs(full[j]-orig['seeds'][str(seed)][arm]['bpb'])<1e-6
    # Use complete-panel token/byte ratio for prefix count extrapolation, isolating selection bias.
    nt=sum(r[:,0].sum() for r in rows);early=sum(r[:2,0].sum() for r in rows);prefix=sum(r[:2,1:].sum(0) for r in rows)/early*nt/den
    def diff(v): return v[...,1::2]-v[...,::2]
    rng=np.random.default_rng(4603); est=[]; cost=[]
    for _ in range(512):
        v=np.zeros(4); k=0
        for r in rows:
            budget=int(np.count_nonzero(r[:2,0]));assert budget>0
            pick,scale=sample(r[:,0],budget,rng);v+=scale@r[pick,1:];k+=len(pick)
        est.append(v/den);cost.append(k)
    d=diff(full);ds=diff(np.array(est));result=dict(documents=len(rows),bytes=den,tokens=int(nt),early_tokens=int(early),full_bpb=full.tolist(),seeds=list(c.SEEDS),full_delta=d.tolist(),prefix_delta=diff(prefix).tolist(),mean_sampled_delta=ds.mean(0).tolist(),sampled_delta_rmse=np.sqrt(np.mean((ds-d)**2,axis=0)).tolist(),fraction_correct_order=(np.sign(ds)==np.sign(d)).mean(0).tolist(),plans=len(est),full_nonempty_groups=sum(int(np.count_nonzero(r[:,0])) for r in rows),prefix_nonempty_groups=sum(int(np.count_nonzero(r[:2,0])) for r in rows),mean_sampled_groups=float(np.mean(cost)))
    with dest.open('x') as f: json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))


if __name__=='__main__': main()
