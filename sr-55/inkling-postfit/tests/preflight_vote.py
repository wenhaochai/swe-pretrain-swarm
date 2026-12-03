"""Run the submitted postfit admission block on eight Gloo ranks with synthetic probe peaks.

CUDA allocation and the probe are mocked. MAX votes, candidate selection, and
all-rank convergence are real; this does not establish H100 headroom.
"""
import argparse
import ast
import contextlib
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def vote_code(path):
    root = ast.parse(path.read_text())
    [block] = [n for n in ast.walk(root) if isinstance(n, ast.If)
               and 'len(stages) == 1' in ast.unparse(n.test)
               and '[postfit]' in ast.unparse(n)]
    return compile(ast.Module(body=[block], type_ignores=[]), str(path), 'exec')


def worker(rank, init, path):
    dist.init_process_group('gloo', init_method=init, rank=rank, world_size=8,
                            timeout=timedelta(seconds=40))
    try:
        code = vote_code(path)
        fake = SimpleNamespace(cuda=SimpleNamespace(empty_cache=lambda: None, OutOfMemoryError=torch.OutOfMemoryError),
                               random=SimpleNamespace(fork_rng=lambda **_: contextlib.nullcontext()),
                               tensor=lambda x, **kw: torch.tensor(x, dtype=kw['dtype']), float32=torch.float32)
        for full, half, expected in [(62., 70., 6), (62.1, 62., 3), (None, 59., 3), (64., None, 0)]:
            calls = []
            def probe(a, *unused):
                n = a.keep_post_layers
                calls.append(n)
                peak = (full if n == 6 else half) if rank == 7 else 55.
                if peak is None:
                    raise torch.OutOfMemoryError('synthetic single-rank probe failure')
                return peak, 0.
            args = argparse.Namespace(keep_post_layers=0, loop_start=3, loop_end=9, checkpoint_loop=1,
                                      split_checkpoint_loop=1, loop_passes=1, preflight=1)
            ns = dict(stages=[1], args=args, device=SimpleNamespace(type='cuda'), smoke_mode=False,
                      torch=fake, argparse=argparse, run_peak_gpu_preflight=probe, max_local_toks=65536,
                      T_final=32768, rank=rank, world=8, use_ddp=True, dist=dist)
            exec(code, ns)
            assert args.keep_post_layers == expected and calls == ([6] if expected == 6 else [6, 3])
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        mp.start_processes(worker, args=('file://' + tmp + '/store', Path(sys.argv[1])),
                           nprocs=8, start_method='fork')
    print('PASS: 4 probe scenarios, 8 ranks, exact production selection block')
