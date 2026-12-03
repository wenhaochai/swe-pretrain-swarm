"""Exercise the shipped preflight control flow; substitute only GPU work on CPU/Gloo."""
import ast
import sys
import tempfile
import time
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def preflight(path):
    tree = ast.parse(path.read_bytes())
    fn, = [item for item in tree.body if getattr(item, 'name', '') == 'run_peak_gpu_preflight']
    tree.body = [fn]
    ns = dict(torch=torch, dist=dist, time=time, _build_inkling_cfg=lambda *args: {},
              _peak_fwd_bwd=lambda *args: (20., 24.))
    exec(compile(tree, str(path), 'exec'), ns)
    return ns[fn.name]


def worker(rank, world, init, old, new):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=init, rank=rank, world_size=world,
                            timeout=timedelta(seconds=30))
    try:
        for path in (old, new):
            args = SimpleNamespace(target_vocab=32768, checkpoint_interior=1,
                                   ckpt_above_nloc=0, split_checkpoint_interior=1)
            err = None
            with patch.object(torch.cuda, 'reset_peak_memory_stats'), patch.object(torch.cuda, 'empty_cache'):
                try:
                    peak, res = preflight(path)(args, 65536, 32768, torch.device('cpu'), rank, world, True)
                    assert (peak, res) == (20., 24.)
                except NameError as e:
                    err = e.name
            assert args.ckpt_above_nloc == 32768
            if path == old:
                # Deliberately gather the exception, instead of stranding the healthy ranks.
                errors = [None] * world
                dist.all_gather_object(errors, err)
                assert errors == ['B_loc'] + [None] * (world - 1), errors
            else:
                assert err is None
                # Same next collective, size and dtype as the caller on the success path.
                pair = torch.tensor([0., peak]); dist.all_reduce(pair, op=dist.ReduceOp.MAX)
                assert pair.tolist() == [0., 20.]
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    old, new = map(Path, sys.argv[1:])
    src = old.read_bytes(); key = b'B_loc={B_loc}xT={T_final}'
    assert src.count(key) == 1 and src.replace(key, b'T={T_final}') == new.read_bytes()
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker, (8, f'file://{tmp}/init', old, new), nprocs=8, start_method='fork')
    print('Parent NameError on rank 0 only; repaired preflight and caller reduction completed on all eight Gloo ranks.')
