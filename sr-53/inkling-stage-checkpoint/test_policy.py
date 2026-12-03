"""Exact matched-step stage-route test in the pinned Inkling model (CPU, train tokens only)."""
import argparse
import copy
import importlib.util
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F


def check(root, seed):
    sys.path.insert(0, str(root))
    from stage_ckpt import enable_stage
    spec = importlib.util.spec_from_file_location('judge_like_inkling', root/'model.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = dict(m.CONFIG, vocab=512, hidden=64, heads=4, kv_heads=2, head_dim=16,
               inter=128, d_rel=8, rel_extent=17, sliding_window_size=16, layers=12,
               loop_num_passes=1, loop_start=3, loop_end=9, seq_len=32,
               emb_drop=0.15, checkpoint_loop=True, split_checkpoint_loop=True)
    ref = m.Inkling2Mini(cfg)
    ref.init_weights(seed)
    cand = copy.deepcopy(ref)
    opts = [torch.optim.AdamW(net.parameters(), lr=.001) for net in [ref, cand]]
    raw = np.memmap('/data/train/tokens.bin', mode='r', dtype=np.uint32)
    rng = np.random.default_rng(seed)
    flags = []
    for step, (T,B) in enumerate([(16,2),(32,1),(32,2)]*2):
        off = rng.integers(len(raw)-T*B-1)
        tok = torch.from_numpy(np.array(raw[off:off+T*B+1], dtype=np.int64)) % cfg['vocab']
        cu = torch.tensor([0,T//2,T*B], dtype=torch.int32)
        obs = []
        for net, opt in zip((ref,cand),opts):
            enable_stage(net, True, {(16,2),(32,1)} if net is cand else set(), T,B*8,8)
            torch.manual_seed(seed+step)
            opt.zero_grad(set_to_none=True)
            h = net.hidden(tok[:-1],cu,T*B-T//2)
            logits = F.linear(h.float(),net.lm_head.weight)
            loss = F.cross_entropy(logits,tok[1:]); loss.backward(); opt.step()
            obs.append((loss.detach(),logits.detach(),torch.get_rng_state()))
        flags.append(cand.c['checkpoint_loop'])
        assert all(torch.equal(a,b) for a,b in zip(*obs))
        for a,b in zip(ref.parameters(),cand.parameters()):
            assert torch.equal(a,b) and ((a.grad is b.grad is None) or torch.equal(a.grad,b.grad))
        print(f'seed={seed} step={step+1} T={T} B_loc={B} checkpoint={int(flags[-1])} CE={obs[0][0].item():.7f}',flush=True)
    assert flags == [False,False,True]*2


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('root',type=Path); a=p.parse_args()
    for seed in (53,54): check(a.root,seed)
