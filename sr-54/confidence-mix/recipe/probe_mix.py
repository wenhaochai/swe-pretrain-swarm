"""Timed paired diagnostic only. Deployment is fixed independently of this result."""
import math
import time
import numpy as np
import torch
import torch.distributed as dist
import model as M
from confidence import apply_window


@torch.no_grad()
def probe(model, head, tok, toks, cats, offs, docs, rank, world):
    t0 = time.monotonic()
    device = model.embed.weight.device
    T = int(model.c['seq_len'])
    wrap = M._M(model, tok, device, T)
    wrap.pointer = head.eval()
    sums = torch.zeros(6, dtype=torch.float64, device=device)
    enter = tok.token_to_id('<tool_call>')
    resets = {tok.token_to_id('</tool_call>'), wrap.eot_id, tok.eos_id}
    for d in list(docs)[:16][rank::world]:
        a,b = map(int, offs[d]); a += max(0,b-a-T)//2; b = min(b,a+T)
        tags = cats[a+1:b]; rows = np.flatnonzero((tags==6)|(tags==7))
        if not len(rows): continue
        seq = np.asarray(toks[a:b], dtype=np.int64); ids = torch.as_tensor(seq,device=device)
        logits = wrap.logits(ids[None])[0]; idx = torch.as_tensor(rows,device=device)
        def bits():
            total = sums.new_zeros(())
            for q in idx.split(128):
                v = logits[q]; target = ids[q+1,None]
                total += (torch.logsumexp(v,1)-v.gather(1,target)[:,0]).double().sum()
            return total / math.log(2)
        base = bits(); apply_window(logits, ids, seq.tolist(), enter, resets); mixed = bits()
        sums[0] += base; sums[1] += mixed; sums[2] += len(rows)
        sums[3] += int(tok.pb_lens[seq[rows+1]].sum()); sums[4] += 1; sums[5] += (mixed < base)
        del logits
    if world>1: dist.all_reduce(sums)
    if rank==0:
        base,mixed,n,nb,docs,wins=sums.tolist()
        print(f'[mix_probe] docs={docs:.0f} wins={wins:.0f} targets={n:.0f} token_bytes={nb:.0f} base_bits={base:.4f} mix_bits={mixed:.4f} delta_bpb={(mixed-base)/nb if nb else float("nan"):.7f} wall_s={time.monotonic()-t0:.2f}',flush=True)
