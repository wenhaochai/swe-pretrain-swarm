"""Run the production stage-plan loop with asymmetric synthetic peaks on eight Gloo ranks."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

spec = importlib.util.spec_from_file_location('preflight_test', Path(__file__).with_name('test_preflight.py'))
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


def worker(rank, rendezvous):
    dist.init_process_group('gloo', init_method='file://' + rendezvous, rank=rank, world_size=8)
    try:
        for unsafe_control in (False, True):
            calls, plan = [], {}
            def probe(args, n, t, *rest):
                count = args.checkpoint_prefix
                calls.append(count)
                if t == 16384 and rank == 3 and count == 0:
                    raise torch.cuda.OutOfMemoryError('synthetic rank-local probe failure')
                if n == 65536 and count == 2 and rank == 7:
                    return 62.25, 0
                if unsafe_control and n == 65536 and count == 6 and rank == 5:
                    return 63., 0
                return 42., 0
            failed = False
            try:
                exec(preflight.probe_loop, dict(stages=[(16384,16,.2),(32768,8,.7),(32768,16,2)],
                     core=6, world=8, max_local_toks=65536, args=SimpleNamespace(), device='cpu',
                     rank=rank, use_ddp=True, ckpt_plan=plan, torch=torch, dist=dist, run_peak_gpu_preflight=probe))
            except RuntimeError as exc:
                if 'control did not fit' not in str(exc):
                    raise
                failed = True
            assert calls == [0,6,0,2,6] and failed == unsafe_control
            assert list(plan.values()) == ([6,0] if unsafe_control else [6,0,6])
            dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    with TemporaryDirectory() as tmp:
        mp.start_processes(worker, args=(tmp+'/rdzv',), nprocs=8, start_method='fork')
    print('Every rank agreed on fallback and unsafe-control abort; real Gloo MAX, synthetic peaks.')
