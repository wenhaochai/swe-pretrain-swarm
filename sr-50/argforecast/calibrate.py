import os
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
import retrieval as R


def calibrate(model, tok, toks, cats, offsets, docs, args, rank, world, device):
    """Fit mixture on held-out train trajectories; compute paired out-of-fit delta."""
    tm = time.monotonic()
    index = R.Retrieval(args.out, tok)
    net = M._M(model, tok, device, args.seq_len)
    train, valid = [], []
    total = [0,0]
    for j,d in enumerate(docs):
        if j % world != rank:
            continue
        start, end = map(int, offsets[d]); stride = args.seq_len // 2
        for lo in range(start,end,stride):
            hi = min(end,lo+args.seq_len)
            x = np.array(toks[lo:hi],dtype='int64'); cat = cats[lo:hi]
            row = index.rows(x); row = row[(row<len(x)-1) & (row >= (0 if lo==start else stride-1))]
            row = row[(cat[row+1]==6)|(cat[row+1]==7)]
            side = int(j % 4 == 0); total[side] += len(row)
            if len(row):
                with torch.no_grad():
                    lg = net.logits(torch.as_tensor(x,device=device)[None])[0]
                    y = torch.as_tensor(x,device=device)
                    for r,c,z,f,l in index.chunks(x,lg,row):
                        target = y[r+1]; p0 = (l.gather(1,target[:,None]).squeeze(1)-z).exp(); pexpert = (target[:,None,None]==c).float().mean(-1)
                        (valid if side else train).append(torch.cat([f,p0[:,None],pexpert],-1).cpu().numpy())
                    del lg
            if hi == end:
                break
    def joined(x):
        return np.concatenate(x) if x else np.empty((0,R.NF+3),np.float32)
    local = (joined(train),joined(valid),total)
    if world > 1:
        parts = [None]*world if rank==0 else None
        dist.gather_object(local,parts,dst=0)
    else:
        parts=[local]
    if rank==0:
        train = np.concatenate([a for a,_,_ in parts]); valid = np.concatenate([b for _,b,_ in parts]); n,m = np.sum([n for _,_,n in parts],axis=0)
        if len(train) and len(valid):
            params = R.fit_gate(train,device)
            z = torch.tensor(valid,device=device); w=R.gate(z[:,:R.NF],params); p=z[:,R.NF:]
            delta=((w*p).sum(-1).clamp_min(1e-30).log2()-p[:,0].clamp_min(1e-30).log2()).sum().item()/max(1,m)
            print(f'[retrieval] fit {len(train)}/{n}, independent check {len(valid)}/{m}, saved bits per arg token={delta:.5f}, mean weights={w.mean(0).tolist()}',flush=True)
            if delta>0:
                torch.save([a.cpu() for a in params],os.path.join(args.out,'retrieval_gate.pt'))
        print(f'[retrieval] calibration {time.monotonic()-tm:.2f}s',flush=True)
    if world>1:
        dist.barrier()
