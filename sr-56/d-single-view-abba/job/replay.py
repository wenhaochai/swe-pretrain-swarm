"""Four matched S2 training blocks: stock index, squeeze, squeeze, stock index."""
import json
import math
import statistics
import time

import torch
import torch.distributed as dist
from train_view import ABBA, arm


def replay(model, run_step, reset, batches, peak_lr, peak_adam_lr, device, args_stats, arg_bytes):
    if arg_bytes <= 0:
        raise ValueError('no train argument bytes in replay')
    world = dist.get_world_size() if dist.is_initialized() else 1
    def reduce(t, op):
        if world > 1:
            dist.all_reduce(t, op)
        return t
    rng = torch.get_rng_state()
    gpu = device.type == 'cuda'
    cuda_rng = torch.cuda.get_rng_state(device) if gpu else None
    results = []
    try:
        for view in ABBA:
            reset()
            torch.set_rng_state(rng)
            if gpu:
                torch.cuda.set_rng_state(cuda_rng, device)
            if gpu:
                torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            times, losses, nlls = [], [], []
            with arm(view):
                for j, batch in enumerate(batches):
                    scale = min((j + 1) / 30., 1.)
                    start = time.perf_counter()
                    loss, _ = run_step(batch, peak_lr*scale, peak_adam_lr*scale, 1., 0., t_frac_cur=.35)
                    if gpu:
                        torch.cuda.synchronize(device)
                    times.append(1000*(time.perf_counter()-start))
                    losses.append(loss.detach()); nlls.append(args_stats[0].detach())
            peak = torch.tensor(torch.cuda.max_memory_allocated(device)/2**30 if gpu else 0., device=device)
            times = reduce(torch.tensor(times, device=device), dist.ReduceOp.MAX).tolist()
            losses = (reduce(torch.stack(losses), dist.ReduceOp.SUM)/world).tolist()
            nll = reduce(torch.stack(nlls).double().sum(), dist.ReduceOp.SUM).item()
            row = dict(view=view, tiles=16, split_checkpoint=bool(model.c['split_checkpoint_loop']),
                       checkpoint=bool(model.c['checkpoint_loop']), ms=times,
                       losses=losses, arg_bytes=arg_bytes, train_arg_bpb=nll/(arg_bytes*math.log(2)),
                       peak_gib=reduce(peak, dist.ReduceOp.MAX).item())
            if not dist.is_initialized() or dist.get_rank()==0:
                print('[attnres_view] '+json.dumps(row), flush=True)
            results.append(row)
    finally:
        torch.set_rng_state(rng)
        if gpu:
            torch.cuda.set_rng_state(cuda_rng, device)
    return results


def summarize(rows, tokens):
    if tuple(r['view'] for r in rows) != ABBA or any(r['tiles'] != 16 for r in rows):
        raise ValueError('incorrect view order or backward tile count')
    if any(any(r[k] != rows[0][k] for k in ('checkpoint','split_checkpoint','arg_bytes')) for r in rows):
        raise ValueError('unmatched checkpoint policy or argument-byte count')
    if any(len(r['losses'])!=11 or len(r['ms'])!=11 for r in rows):
        raise ValueError('incomplete trajectory')
    for r in rows:
        if not all(math.isfinite(x) for x in [*r['losses'], *r['ms'], r['train_arg_bpb'], r['peak_gib']]):
            raise ValueError('nonfinite replay measurement')
    med = [statistics.median(r['ms'][3:]) for r in rows]
    # Check the full range at each matched update. Comparing with just the
    # first stock block can miss opposite-signed drift in the reverse pair.
    dl = max(max(xs)-min(xs) for xs in zip(*(r['losses'] for r in rows)))
    bpbs = [r['train_arg_bpb'] for r in rows]
    db = max(bpbs)-min(bpbs)
    return dict(order=list(ABBA), tiles=16, steady_ms=med, tok_s=[round(tokens*1000/t) for t in med],
                ratios_by_order=[med[0]/med[1],med[3]/med[2]], peak_gib=[r['peak_gib'] for r in rows],
                max_loss_gap=dl, max_train_arg_bpb_gap=db, parity_ok=max(dl,db)<=.005)
