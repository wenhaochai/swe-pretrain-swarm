"""Two CPU rank slices reduced in one process, without timing communication."""
import copy
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), sys.argv[1], '/task']
from active_rows import active_rows
import model as M
import train as trainer


def update(m, opt, windows, bitmap):
    v = m.c['vocab']
    idx = torch.from_numpy(active_rows(windows,v) if bitmap else np.unique(np.concatenate(windows)))
    rank_grads, losses = [], []
    for win in windows:
        m.zero_grad(set_to_none=True)
        ids = torch.from_numpy(win); n = len(win)
        cu = torch.tensor([0,n],dtype=torch.int32)
        w = torch.ones(n); w[-1]=0
        g = torch.zeros_like(m.lm_head.weight)
        h = m.hidden(ids,cu,n)
        loss = trainer.ChunkedCE.apply(h,m.lm_head.weight,ids.roll(-1),w,128,g)
        loss.backward(); m.lm_head.weight.grad = g
        losses.append(loss.item())
        rank_grads.append([p.grad.detach() if p.grad is not None else None for p in m.parameters()])
    for p,a,b in zip(m.parameters(),*rank_grads):
        if a is None:
            assert b is None
            continue
        if p is m.embed.weight:
            rows = (a.index_select(0,idx)+b.index_select(0,idx))*.5
            p.grad = torch.zeros_like(p).index_copy_(0,idx,rows)
            assert torch.equal(p.grad,(a+b)*.5)
        else:
            p.grad = (a+b)*.5
    opt.step(.01,.004)
    return losses


def main():
    torch.set_num_threads(1); rng = np.random.default_rng(5458)
    c = dict(M.CONFIG,vocab=512,hidden=48,inter=96,heads=4,kv_heads=2,head_dim=12,layers=7,
             loop_start=2,loop_end=6,loop_num_passes=2,n_layers_per_attn_res_block=2,
             d_rel=8,rel_extent=32,sliding_window_size=32,log_scaling_n_floor=8,loop_gate_rank=8)
    m = M.Inkling2Mini(c); m.init_weights(5458)
    models = [m,copy.deepcopy(m)]; opts = [trainer.MuonH(net) for net in models]
    times = [[],[]]
    for step in range(12):
        windows = [rng.integers(0,192,64),rng.integers(128,480,64)]
        pair = []
        for arm in (step%2,1-step%2):
            start = time.perf_counter()
            pair.append(update(models[arm],opts[arm],windows,arm))
            if step>=2: times[arm].append(time.perf_counter()-start)
        assert np.isfinite(pair).all() and pair[0]==pair[1]
        assert all(torch.equal(p,q) for p,q in zip(*[m.parameters() for m in models]))
    print('12 equal updates, 24 equal rank losses, final pair:',pair[0],
          'steps/s:',*[1/statistics.median(v) for v in times])


if __name__=='__main__':main()
