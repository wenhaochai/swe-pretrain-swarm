"""Compare six execution paths on the same packed S2 updates, then discard their weights.

All costs are inside train.py. Times exclude loading the replay batches, restoring model
and optimizer, per-arm compilation, HBM probes and reductions used only for reporting.
"""
import json
import math
import statistics
import time

import torch
import torch.distributed as dist


def replay(M, model, run_step, reset, batches, peak_lr, peak_adam_lr, device, compile_mlps, args_stats, arg_bytes):
    from inkling_attnres_patch import install
    import inkling_attnres_v2 as ar
    import inkling_direct3 as direct3

    rank = dist.get_rank() if dist.is_initialized() else 0
    def reduce(t, op):
        if dist.is_initialized():
            dist.all_reduce(t, op)
        return t

    original_ckpt = model.c['checkpoint_loop']
    base_rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device)
    results = []
    # Palindrome for cancelling linear clock drift; contiguous and identical training
    # examples at each index. Batches are device-owned (not loader staging views).
    arms = [(True, "stock"), (False, "stock"), (False, "tiled"), (True, "direct"),
            (False, "direct"), (True, "tiled")]
    try:
        for ckpt, kind in arms + arms[::-1]:
            reset()
            torch.set_rng_state(base_rng)
            torch.cuda.set_rng_state(cuda_rng, device)
            model.c['checkpoint_loop'] = ckpt
            undo = install(M, compile_mlps=compile_mlps) if kind != "stock" else None
            undo_direct = direct3.install(ar) if kind == "direct" else None
            try:
                torch.cuda.synchronize(device)
                if dist.is_initialized():
                    dist.barrier()
                torch.cuda.reset_peak_memory_stats(device)
                wall, losses, arg_nll = [], [], []
                for j, batch in enumerate(batches):
                    # Set a nonzero LR, exercising optimizer math as well as the trunk.
                    scale = min((j + 1) / 30.0, 1.0)
                    torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    loss, _ = run_step(batch, peak_lr * scale, peak_adam_lr * scale, 1., 0., t_frac_cur=.35)
                    torch.cuda.synchronize(device)
                    wall.append(1000 * (time.perf_counter() - t0))
                    losses.append(loss.detach())
                    arg_nll.append(args_stats[0].detach())
                peak = torch.tensor(torch.cuda.max_memory_allocated(device)/2**30, device=device)
                ms = reduce(torch.tensor(wall, device=device), dist.ReduceOp.MAX).tolist()
                loss_rows = reduce(torch.stack(losses), dist.ReduceOp.SUM)
                loss_rows /= dist.get_world_size() if dist.is_initialized() else 1
                nll = reduce(torch.stack(arg_nll).double().sum(), dist.ReduceOp.SUM).item()
                row = dict(train_arg_bpb=nll / (max(1, arg_bytes) * math.log(2)), arg_bytes=arg_bytes, ckpt=ckpt, kind=kind, losses=loss_rows.tolist(), ms=ms,
                           steady_ms=statistics.median(ms[3:]), peak_gib=reduce(peak, dist.ReduceOp.MAX).item())
                if rank == 0:
                    print('[replay] ' + json.dumps(row), flush=True)
                results.append(row)
            finally:
                if undo_direct is not None:
                    undo_direct()
                if undo is not None:
                    undo()
    finally:
        model.c['checkpoint_loop'] = original_ckpt
        torch.set_rng_state(base_rng)
        torch.cuda.set_rng_state(cuda_rng, device)
    return results


def summarize(rows, tokens):
    report = {}
    base = rows[0]
    for ckpt in (True, False):
        for kind in ("stock", "tiled", "direct"):
            pair = [r for r in rows if (r['ckpt'],r['kind'])==(ckpt,kind)]
            ms = statistics.median(v for r in pair for v in r['ms'][3:])
            report[f"{'split' if ckpt else 'no-ckpt'}-{kind}"] = {
                'ms':round(ms,3), 'tok_s':round(tokens*1e3/ms),
                'peak_gib':max(r['peak_gib'] for r in pair),
                'max_abs_loss_delta':max(abs(l-u) for r in pair for l,u in zip(r['losses'],base['losses'])),
                'max_abs_arg_bpb_delta':max(abs(r['train_arg_bpb']-base['train_arg_bpb']) for r in pair),
                'block_ms':[r['steady_ms'] for r in pair],
            }
    return report
