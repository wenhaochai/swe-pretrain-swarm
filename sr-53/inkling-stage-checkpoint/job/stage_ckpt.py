"""Decide which strict sub-peak shapes can skip Inkling's activation checkpoints."""
import copy
import math

import torch
import torch.distributed as dist


def certified_shapes(args, stages, world, device, rank, run_peak):
    """Keep the parent's peak-shape decision; probe only smaller local token counts."""
    if not (device.type == 'cuda' and args.preflight and args.try_no_ckpt and
            args.loop_passes == 1 and args.checkpoint_loop and not 0 < args.max_steps <= 16):
        return frozenset()
    shapes = {(T, B // world) for T, B, _ in stages}
    peak_n = max(t*b for t, b in shapes)
    probe_args = copy.copy(args)
    probe_args.checkpoint_loop = 0
    accepted = set()
    # The parent's initialization, training dropout and minibatch RNG streams must
    # not advance on behalf of a diagnostic. Peak probes have no model collectives.
    with torch.random.fork_rng(devices=[device]):
        for T, B in sorted(shapes):
            if T*B >= peak_n:
                continue
            stats = torch.zeros(2, device=device)
            try:
                peak, _ = run_peak(probe_args, T*B, T, device, rank, world, world > 1)
                stats[1] = peak if math.isfinite(peak) and peak > 0 else float('inf')
            except torch.cuda.OutOfMemoryError:
                stats[0] = 1
            except Exception as exc:
                print(f'[ckpt-shape] rank={rank} T={T} B_loc={B} probe failed: {exc!r}', flush=True)
                stats[0] = 2
            torch.cuda.empty_cache()
            if world > 1:
                dist.all_reduce(stats, op=dist.ReduceOp.MAX)
            failed, peak = stats.tolist()
            if failed == 2:
                raise RuntimeError(f'non-memory preflight failure on a rank at T={T}, B_loc={B}')
            ok = not failed and peak <= 62.0
            if ok:
                accepted.add((T, B))
            if rank == 0:
                print(f'[ckpt-shape] T={T} B_loc={B} peak_alloc={peak:.2f}GiB no_ckpt={int(ok)}', flush=True)
    return frozenset(accepted)


def enable_stage(model, default_ckpt, certified, T, B, world):
    model.c['checkpoint_loop'] = bool(default_ckpt and (T, B // world) not in certified)
