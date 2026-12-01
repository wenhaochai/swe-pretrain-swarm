"""Train-only geometry, not a GPU benchmark. python -I -B attention_work.py SOURCE
Fit an ephemeral BPE; pick one uniform crop from each sampled long session per T.
Exclude shorter sessions (no packing). Report causal attention pairs per head and
layer rows, summed over the actual 20-layer window schedule. All arms use identical crops.
"""
import argparse
import json
import sys
from pathlib import Path
import numpy as np


def pairs(n, windows):
    out=0
    for w in windows:
        k=n if w < 0 else min(n,w+1)  # attention includes current key
        out += k*(k+1)//2 + (n-k)*k
    return out


def pad_pairs(n, windows):
    return (n//128)*pairs(128,windows)+pairs(n%128,windows)


def matched_pairing(rows, T, fast, mid, permutations=64):
    # Compare the identical group of sixteen crops. Only their rank assignment changes.
    values=np.asarray(rows,dtype=np.int64)[:,1]; n=len(values)//16*16
    rng=np.random.default_rng(5522); metrics=[]
    lut=np.array([pairs(k,mid) for k in range(int(values.max())+1)],dtype=np.int64)
    dlut=np.array([pad_pairs(k,mid) for k in range(256)],dtype=np.int64)
    def load(x):
        real=x.sum(-1); pad=(-real)%256
        layer=2*T*10+(real+pad)*10
        attn=2*pairs(T,fast)+lut[x].sum(-1)+dlut[pad]
        return np.stack([real,layer,attn],axis=-1)
    for _ in range(permutations):
        group=rng.permutation(values)[:n].reshape(-1,16)
        original=group.reshape(-1,8,2); ordered=np.sort(group,axis=1)
        paired=np.stack([ordered[:,:8],ordered[:,8:][:,::-1]],axis=-1)
        assert np.array_equal(np.sort(paired.reshape(-1,16),axis=1),ordered)
        a,b=load(original),load(paired)
        assert np.array_equal(a[:,:,0].sum(1),b[:,:,0].sum(1))
        metrics.append([a.max(1).mean(0),b.max(1).mean(0),a.mean((0,1)),b.mean((0,1))])
    a,b,c,d=np.mean(metrics,axis=0)
    return dict(fields=['real_middle_positions','padded_layer_rows','attention_pairs_per_head'],permutations=permutations,groups_per_permutation=n//16,baseline_mean_max=a.tolist(),paired_mean_max=b.tolist(),paired_over_baseline_max=(b/a).tolist(),paired_over_baseline_mean=(d/c).tolist())


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('source', type=Path)
    p.add_argument('--sessions',type=int,default=768); p.add_argument('--fit-docs',type=int,default=2800); a=p.parse_args()
    sys.path.insert(0,str(a.source.resolve())); import train as tr
    tok,off=tr.load_source_tokens('/data/train'); dec=tr.SourceDecoder('/data/tokenizer/tokenizer.json'); rng=np.random.default_rng(5519)
    sample=rng.choice(len(off),a.sessions,replace=False)
    bpe=tr.fit_copy_tokenizer(tok,off,dec,32768,a.fit_docs,0,exclude_src_set=set(sample.tolist()),slice_toks=4096,max_mb=48.,tc_frac=.1)
    op,cl,eot=[bpe.token_to_id(x) for x in ('<tool_call>','</tool_call>','<|eot_id|>')]; assert None not in (op,cl,eot)
    sched=(1024,2048,4096,8192,2048,-1); windows=[sched[i%6] if i!=19 else -1 for i in range(20)]; fast=windows[:5]+windows[15:]; mid=windows[5:15]
    obs={T:[] for T in (16384,32768)}
    for idx in sample:
        lo,hi=map(int,off[idx]); text,_,_=dec.decode_body(tok,lo,hi); ids=np.array(bpe.encode(text),np.int32)
        for T,rows in obs.items():
            if len(ids)<T: continue
            start=int(rng.integers(len(ids)-T+1)); x=ids[start:start+T]; pos=np.arange(T)
            opened=np.maximum.accumulate(np.where(x==op,pos,-1)); closed=np.maximum.accumulate(np.where((x==cl)|(x==eot),pos,-1)); active=opened>closed
            fixed=pos%4==0; full=fixed|active; half=fixed|(active&((pos-opened)%2==0))
            rows.append([int(m.sum()) for m in (fixed,full,half)])
    result={}
    for T,rows in obs.items():
        assert len(rows)>8; batch=32768//T; costs=[]
        for j in range(0,len(rows)-batch+1,batch):
            q=np.array(rows[j:j+batch]); out=[]
            for arm in range(3):
                lengths=list(map(int,q[:,arm])); real=sum(lengths); pad=(-real)%256 if arm else 0; pad=min(pad,T*batch-real)
                total_pairs=batch*pairs(T,fast)+sum(pairs(n,mid) for n in lengths)+pad_pairs(pad,mid)
                out.append([real,batch*T*10+(real+pad)*10,total_pairs]);
            costs.append(out)
        costs=np.asarray(costs,dtype=np.float64); g=len(costs)//8*8; assert g>=8
        busiest=costs[:g].reshape(-1,8,3,3).max(axis=1).mean(axis=0)
        mean=costs.mean(axis=0); result[T]=dict(eligible_crops=len(rows),rank_batches=len(costs),eight_rank_groups=g//8,fields=['real_middle_positions','padded_layer_rows','attention_pairs_per_head'],arms=['fixed','full','half'],mean=mean.tolist(),mean_ratio=(mean/mean[:1]).tolist(),mean_rank_max_ratio=(busiest/busiest[:1]).tolist())
    result[16384]["within_step_pairing"]=matched_pairing(obs[16384],16384,fast,mid)
    print(json.dumps(dict(sample_sessions=a.sessions,fit_docs=a.fit_docs,vocab=bpe.vocab_size,stages=result)),flush=True)

if __name__=='__main__': main()
