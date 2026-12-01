"""Static readout correction for tokenizer-induced next-token constraints."""
import os
import math
import numpy as np
import torch
import torch.distributed as dist


def build(tok, ids, cats, offs, held, seed):
    V=tok.vocab_size
    terminal=np.array([b[-1] if b else 256 for b in tok.pb],np.int32)
    counts=np.zeros((257,V),np.float32)
    rng=np.random.default_rng((seed,1756))
    docs=np.array(sorted(set(range(len(offs)))-set(held)))
    for d in rng.permutation(docs)[:4096]:
        lo,hi=offs[d]; x=ids[lo:hi]; target=x[1:]; c=cats[lo+1:hi]
        sel=(c==6)|(c==7)
        np.add.at(counts,(terminal[x[:-1][sel]],target[sel]),1.)
    marginal=counts.sum(0)+.2
    marginal/=marginal.sum()
    # Multiplicative correction relative to the unconditioned arguments' prior.
    norm=counts.sum(1,keepdims=True)+64
    score=np.clip(np.log((counts+64*marginal)/(norm*marginal)),-8.,5.)
    # Store mergeability as eight 1-bit flags per byte rather than a float V x V.
    matrix=np.zeros((V,(V+7)//8),np.uint8)
    mr=tok.mergeable_ranks
    for b in mr:
        for j in range(1,len(b)):
            left=mr.get(b[:j]); right=mr.get(b[j:])
            if left is not None and right is not None:
                matrix[left,right//8] |= 1<<(right%8)
    return dict(terminal=torch.from_numpy(terminal.astype(np.int64)),score=torch.from_numpy(score.astype(np.float16)),packed=torch.from_numpy(matrix))


class Readout:
    def __init__(self, state, device):
        self.alpha,self.beta=state.get('coeff',(0.,0.))
        self.terminal=state['terminal'].to(device); self.score=state['score'].to(device); self.packed=state['packed'].to(device)
        self.bits=torch.arange(8,device=device,dtype=torch.uint8)

    def features(self,left):
        cls=self.score[self.terminal[left]].float()
        bad=((self.packed[left,:,None]>>self.bits)&1).reshape(len(left),-1)[:,:cls.shape[1]]
        return cls,bad

    def apply(self,logits,left):
        cls,bad=self.features(left)
        return logits + self.alpha*cls - self.beta*bad.float()


@torch.no_grad()
def calibrate(M,model,tok,ids,cats,offs,held,rank,world,out,seed):
    # Feature tables built from non-held train docs, then evaluated on an untouched train partition.
    path=os.path.join(out,'boundary.pt'); device=model.embed.weight.device
    if rank==0: torch.save(build(tok,ids,cats,offs,held,seed),path)
    if world>1: dist.barrier()
    state=torch.load(path,map_location='cpu',weights_only=True); read=Readout(state,device)
    grid=[(a,b) for a in (0.,.06,.16,.32) for b in (0.,1.,4.,8.)]
    # Select on parity 0; report the chosen arm on disjoint parity 1.
    stats=torch.zeros((2,len(grid)+2),device=device,dtype=torch.float64)
    T=model.c['seq_len']; rope=M.rope_tables(T,model.c['rope_dim'],model.c['rope_theta'],device)
    W=model.lm_head.weight.to(torch.bfloat16 if device.type=='cuda' else torch.float32)
    et=tok.token_to_id('<|eot_id|>'); rng=np.random.default_rng((seed,35642,rank))
    for z in range(rank,len(held),world):
        lo,hi=map(int,offs[held[z]]); lo+=int(rng.integers(max(1,hi-lo-T+1))); hi=min(hi,lo+T)
        c=cats[lo+1:hi]; ix=np.flatnonzero((c==6)|(c==7))
        if len(ix)>2048: ix=np.sort(rng.choice(ix,2048,replace=False))
        if not len(ix): continue
        x=torch.as_tensor(np.array(ids[lo:hi],np.int64),device=device)
        cu,_,pos,dk=M.doc_boundaries_and_pos(x[None],tok.eos_id)
        h=model.hidden(x,rope[0][pos],rope[1][pos],dk,cu,len(x),log_pos=torch.log1p(pos.float()/16),sink_local=(~dk)|(x==et))
        split=z%2; stats[split,-2]+=len(ix); stats[split,-1]+=int(tok.pb_lens[ids[lo+1+ix]].sum())
        for q in torch.as_tensor(ix,device=device).split(128):
            lg=(h[q]@W.T).float(); cls,bad=read.features(x[q]); y=x[q+1]
            for k,(a,b) in enumerate(grid):
                s=lg + a*cls - b*bad.float(); nll=s.logsumexp(-1)-s.gather(1,y[:,None]).flatten()
                stats[split,k]+=nll.sum(dtype=torch.float64)
    if world>1: dist.all_reduce(stats)
    if rank==0:
        n=stats.cpu().numpy(); bpb=n[:,:-2]/(np.maximum(n[:,-1:],1)*math.log(2)); idx=int(np.argmin(bpb[0]))
        state['coeff']=grid[idx]; torch.save(state,path)
        print('[boundary calibration] coeff=',grid[idx], 'bytes=',n[:,-1].tolist(),'validation BPB baseline/selected=',bpb[1,[0,idx]].tolist(), 'fit/validation grids=',bpb.tolist(),flush=True)
