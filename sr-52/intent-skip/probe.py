import math

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import model as M


@torch.no_grad()
def check_plan(model, tok, toks, cats, offs, docs, rank, world, device):
    """Compare the same held-train predictions with and without the residual."""
    m = model.c
    rope = M.rope_tables(m['seq_len'], m['rope_dim'], m['rope_theta'], device)
    W = model.lm_head.weight.to(torch.bfloat16 if device.type == 'cuda' else torch.float32)
    stats = torch.zeros(8, device=device, dtype=torch.float64)
    for doc in docs[rank::world]:
        lo, hi = map(int, offs[doc]); lo = (lo + max(lo, hi - m['seq_len'])) // 2
        hi = min(hi, lo + m['seq_len'])
        if hi - lo < 2:
            continue
        x = torch.from_numpy(np.array(toks[lo:hi], dtype=np.int64)).to(device)
        tag = np.asarray(cats[lo+1:hi]); idx = np.flatnonzero((tag == 6) | (tag == 7))
        if not idx.size:
            continue
        cu, _, pos, keep = M.doc_boundaries_and_pos(x[None], tok.eos_id)
        h = model._trunk(x, rope[0][pos], rope[1][pos], keep, cu, len(x), log_pos=torch.log1p(pos.float()/16.), sink_local=(~keep) | (x == m['eot_id']))
        ch, _, slot = model.intent.state(x, keep, h)
        for ind in np.array_split(idx, max(1,(len(idx)+255)//256)):
            qi = torch.as_tensor(ind, device=device); y = x[qi+1]
            bare = F.cross_entropy((h[qi] @ W.T).float(), y, reduction='none')
            full = F.cross_entropy((ch[qi] @ W.T).float(), y, reduction='none')
            b = torch.from_numpy(tok.pb_lens[toks[lo+ind+1].astype(np.int64)]).to(device)
            for j,cat in enumerate((6,7)):
                mask = torch.as_tensor(tag[ind] == cat, device=device)
                stats[4*j:4*j+4] += torch.stack(((bare*mask).sum(), (full*mask).sum(), (b*mask).sum(), ((slot[qi]>0)*mask).sum()))
    if world > 1:
        dist.all_reduce(stats)
    if rank == 0:
        for j,key in enumerate(('novel','repeated')):
            base, full, size, covered = stats.tolist()[4*j:4*j+4]
            scale = 1/(math.log(2)*max(size,1))
            print(f'[plan-held-train] {key} bytes={size:.0f} active_tokens={covered:.0f} bypass={base*scale:.6f} full={full*scale:.6f} delta={(full-base)*scale:.6f}', flush=True)
