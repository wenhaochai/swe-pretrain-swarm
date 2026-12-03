"""Exercise the actual no-checkpoint preflight control with two Gloo ranks, no GPU.

Use python -IB -m torch.distributed.run --master_addr 127.0.0.1 --nproc-per-node 2
and this script's absolute path. No model, data or production CUDA measurements.
"""
import ast
from pathlib import Path
from types import SimpleNamespace
import traceback

import torch
import torch.distributed as dist


def main():
    # Compile only the trainer's preflight loop: inject a rank-local probe and
    # run its unmodified exception handling, real collective and admission checks.
    path = Path(__file__).resolve().parents[1] / 'job/train.py'
    tree = ast.parse(path.read_text())
    loop, = [n for n in ast.walk(tree) if isinstance(n, ast.While) and any(
        isinstance(x, ast.Name) and x.id == 'run_peak_gpu_preflight' for x in ast.walk(n))]
    step = compile(ast.Module([loop], []), str(path), 'exec')
    dist.init_process_group('gloo')
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        assert world == 2
        for scenario, err in [('pass', None), ('boundary', None), ('margin', 'headroom'),
                              ('oom', 'headroom'), ('fatal', 'failed on at least one rank')]:
            def fake(*args):
                if rank:
                    if scenario == 'fatal': raise ValueError('injected compile failure')
                    if scenario == 'oom': raise torch.cuda.OutOfMemoryError('injected OOM')
                    if scenario == 'margin': return 62.1, 65.
                    if scenario == 'boundary': return 62., 65.
                return 35., 38.
            env = dict(run_peak_gpu_preflight=fake, args=SimpleNamespace(paired_replay=1),
                       max_local_toks=32768, T_final=32768, device=torch.device('cpu'), rank=rank,
                       world=world, use_ddp=True, try_no_ckpt=True, torch=torch, dist=dist, traceback=traceback)
            result = None
            try:
                exec(step, env)
            except RuntimeError as exc:
                result = str(exc)
            assert result is None if err is None else result is not None and err in result, (scenario, result)
            dist.barrier()
            if not rank: print(f'{scenario}: both ranks agreed', flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()
