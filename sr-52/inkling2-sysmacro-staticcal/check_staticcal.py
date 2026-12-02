"""Two-rank CPU integration check, including an empty rank and chunked targets."""
import os
from pathlib import Path
import sys
import tempfile
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import train as T
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from types import SimpleNamespace


def check(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method='file://'+path, rank=rank, world_size=2)
    try:
        torch.manual_seed(5212)
        rng = np.random.default_rng(5212)
        n, v = 400, 29
        h = torch.randn(n, 8)
        head = torch.nn.Linear(8, v, bias=False)
        model = SimpleNamespace(c={'seq_len': n}, lm_head=head, hidden=lambda ids, cu, mx: h)
        tok = SimpleNamespace(pb_lens=np.ones(v, dtype=np.int64), bos_id=0, eos_id=v-1)
        ids = rng.integers(1, v-1, n); cats = np.full(n, 6, dtype=np.uint8)
        args = (model, tok, ids, cats, np.array([[0,n]]), [0], n, torch.device('cpu'), rank, 2, True)
        stats = torch.zeros(len(T.CAL_SCALES)+1, dtype=torch.float64)
        T.eval_static_val_bpb(*args, max_windows=1, cal_stats=stats)
        logits = head(h[:-1]).detach().double(); tgt = torch.from_numpy(ids[1:])
        oracle = torch.stack([F.cross_entropy(logits*s, tgt, reduction='sum') for s in T.CAL_SCALES])
        torch.testing.assert_close(stats[:-1], oracle, rtol=1e-6, atol=1e-4)
        assert stats[-1] == n-1
        scale = T.select_cal_scale(stats.numpy()); assert scale == T.CAL_SCALES[oracle.argmin()] and scale != 1
        identity = T.eval_static_val_bpb(*args, max_windows=1)
        assert abs(identity - oracle[0].item()/((n-1)*np.log(2))) < 1e-6
        with torch.no_grad(): head.weight.mul_(scale)
        after = T.eval_static_val_bpb(*args, max_windows=1)
        assert abs(after-oracle.min().item()/((n-1)*np.log(2))) < 1e-6
        assert T.select_cal_scale(np.zeros(len(stats))) == 1
        assert T.select_cal_scale(np.full(len(stats), np.nan)) == 1
        assert T.select_cal_scale(np.r_[np.ones(len(T.CAL_SCALES)),300]) == 1
        if rank == 0: print(f'gloo=2 targets={n-1} unit_bpb={identity:.6f} folded_bpb={after:.6f} inverse_temp={scale}')
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.start_processes(check, args=(os.path.join(tmp,'init'),), nprocs=2, start_method='fork')
