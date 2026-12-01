import os
import time

import numpy as np
import torch
import torch.distributed as dist

import model as M
from apply_support import apply
from support import build, transitions


@torch.no_grad()
def calibrate(model, tok, toks, cats, offsets, docs, args, rank, world, device):
    # Split row construction and verification over ranks would save little vs
    # a single ~32K-row host build. All artifacts live under the timed output.
    t = time.monotonic()
    table_path = os.path.join(args.out, 'pair_support.npy')
    if rank == 0:
        table = build(tok)
        np.save(table_path, table)
        print(f'[support] built packed table in {time.monotonic()-t:.2f}s', flush=True)
    if world > 1:
        dist.barrier()
    table = np.load(table_path, mmap_mode='c')
    packed = torch.from_numpy(table).to(device)
    net = M._M(model, tok, device, args.seq_len)
    # All probabilities come from the frozen trunk on gradient-held-out TRAIN.
    # Check whole documents, score each argument-token decision once.
    stats = torch.zeros(5, device=device, dtype=torch.float64)
    for j in range(rank, len(docs), world):
        lo, hi = map(int, offsets[docs[j]])
        ids = np.asarray(toks[lo:hi],dtype=np.int64)
        stats[0] += float(transitions(table, ids).sum())
        stats[1] += float(max(0,len(ids)-1))
        for p in range(0,len(ids),args.seq_len//2):
            x = ids[p:p+args.seq_len]
            target_cat = cats[lo+p+1:lo+p+len(x)]
            eligible = (target_cat == 6) | (target_cat == 7)
            if p:
                eligible[:args.seq_len//2-1] = False
            idx = np.flatnonzero(eligible)
            if len(idx):
                inp = torch.tensor(x,device=device)
                logits = net.logits(inp[None])[0]
                for z in range(0,len(idx),256):
                    row = torch.from_numpy(idx[z:z+256]).to(device)
                    lg = logits.index_select(0,row)
                    y = inp[row+1,None]
                    before = torch.logsumexp(lg,1) - lg.gather(1,y).squeeze(1)
                    apply(lg, inp[row], packed)
                    after = torch.logsumexp(lg,1) - lg.gather(1,y).squeeze(1)
                    stats[2] += (before-after).double().sum() / np.log(2.)
                    stats[3] += len(row)
                stats[4] += float(tok.pb_lens[x[idx+1]].sum())
                del logits
            if p+len(x) == len(ids): break
    if world>1:
        dist.all_reduce(stats)
    if rank==0:
        errors,n,saved,nt,nb = stats.tolist()
        enabled = (errors==0 and nt>0 and saved>0.)
        if enabled:
            with open(os.path.join(args.out,'support_enabled'),'w') as f: f.write('1\n')
        print(f'[support] violations {errors:.0f}/{n:.0f}, args {nt:.0f} targets/{nb:.0f} bytes, saved {saved/max(1,nt):.6f} bits/arg token, {saved/max(1,nb):.7f} bits/arg byte, enabled={enabled}, elapsed {time.monotonic()-t:.2f}s',flush=True)
