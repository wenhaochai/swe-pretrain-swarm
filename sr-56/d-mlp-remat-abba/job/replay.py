"""Four matched S2 training blocks at rematerialization budgets 1, .75, .75, 1."""
import hashlib
import json
import math
import statistics
import struct
import time

import torch
import torch.distributed as dist
from train_remat import ABBA, arm


_CHUNK_BYTES = 4 << 20


def _tensor_bytes(h, t):
    """Feed logical row-major bytes, bounding both packing and host copies."""
    if not t.numel():
        return
    limit = _CHUNK_BYTES // t.element_size()
    if t.is_contiguous() or t.numel() <= limit:
        flat = t.contiguous().view(-1)
        # A one-element view may count as contiguous despite a non-unit stride.
        if flat.stride(0) != 1:
            flat = flat.clone(memory_format=torch.contiguous_format)
        for start in range(0, flat.numel(), limit):
            chunk = flat[start:start + limit].view(torch.uint8).cpu()
            h.update(memoryview(chunk.numpy()))
    else:
        # Flattening a large transpose would materialize the entire tensor.
        dim = next(i for i, size in enumerate(t.shape) if size > 1)
        width = max(1, limit // (t.numel() // t.size(dim)))
        for start in range(0, t.size(dim), width):
            _tensor_bytes(h, t.narrow(dim, start, min(width, t.size(dim) - start)))


@torch.no_grad()
def state_digest(model, opt, mtp_mod, mtp_opt):
    """SHA-256 of persistent training state on *this* rank (not gradient scratch)."""
    h = hashlib.sha256()

    def header(*fields):
        data = json.dumps(fields, separators=(',', ':')).encode()
        h.update(struct.pack('>Q', len(data)))
        h.update(data)

    def visit(x):
        if isinstance(x, torch.Tensor):
            header('tensor', str(x.dtype), list(x.shape))
            _tensor_bytes(h, x.detach())
        elif isinstance(x, dict):
            header('dict', len(x))
            for k in sorted(x):
                visit(k)
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            header(type(x).__name__, len(x))
            for v in x:
                visit(v)
        elif isinstance(x, float):
            header('float64')
            h.update(struct.pack('>d', x))
        else:
            header(type(x).__name__, x)

    # Adam state_dict uses stable group/parameter indices, not object IDs. Both
    # Adam instances may be recreated by reset; read their current state here.
    visit({'model': model.state_dict(),
           'zero1': {k: getattr(opt, k) for k in (
               'P_sh', 'buf_sh', 'v_bufs', 'w_act_tot', 'head_sh', 'head_act_pad',
               'h_mu_sh', 'h_nu_sh', 't', 'cum_b1', 'cum_b2_head', 'cum_b2_muon')},
           'adam': opt.adam.state_dict(),
           'mtp': None if mtp_mod is None else mtp_mod.state_dict(),
           'mtp_adam': None if mtp_opt is None else mtp_opt.state_dict()})
    return h.hexdigest()


def replay(model, run_step, reset, batches, peak_lr, peak_adam_lr, device, args_stats, arg_bytes,
           state_digest_fn):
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
        for block, budget in enumerate(ABBA):
            reset()
            torch.set_rng_state(rng)
            if gpu:
                torch.cuda.set_rng_state(cuda_rng, device)
                torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()
            if gpu:
                torch.cuda.reset_peak_memory_stats(device)
            times, losses, nlls = [], [], []
            with arm(budget, device):
                for j, batch in enumerate(batches):
                    scale = min((j + 1) / 30., 1.)
                    start = time.perf_counter()
                    loss, _ = run_step(batch, peak_lr*scale, peak_adam_lr*scale, 1., 0., t_frac_cur=.35)
                    if gpu:
                        torch.cuda.synchronize(device)
                    times.append(1000*(time.perf_counter()-start))
                    # These scalar buffers may be overwritten by the next update.
                    losses.append(loss.detach().clone())
                    nlls.append(args_stats[0].detach().clone())
                    if gpu:
                        # Do not charge these asynchronous copies to the next step.
                        torch.cuda.synchronize(device)
            peak = torch.tensor(torch.cuda.max_memory_allocated(device)/2**30 if gpu else 0., device=device)
            times = reduce(torch.tensor(times, device=device), dist.ReduceOp.MAX).tolist()
            losses = (reduce(torch.stack(losses), dist.ReduceOp.SUM)/world).tolist()
            nll = reduce(torch.stack(nlls).double().sum(), dist.ReduceOp.SUM).item()
            digest = state_digest_fn()
            if block == 0:
                baseline = digest
            matches = reduce(torch.tensor(int(digest == baseline), device=device), dist.ReduceOp.SUM).item()
            row = dict(block=block, budget=budget, tiles=16, split_checkpoint=bool(model.c['split_checkpoint_loop']),
                       checkpoint=bool(model.c['checkpoint_loop']), ms=times,
                       losses=losses, arg_bytes=arg_bytes, train_arg_bpb=nll/(arg_bytes*math.log(2)),
                       peak_gib=reduce(peak, dist.ReduceOp.MAX).item(), state_match_ranks=matches,
                       world_size=world, state_match_all_ranks=(matches == world))
            if not dist.is_initialized() or dist.get_rank()==0:
                print('[remat_replay] '+json.dumps(dict(row, rank0_state_digest=digest)), flush=True)
            results.append(row)
    finally:
        torch.set_rng_state(rng)
        if gpu:
            torch.cuda.set_rng_state(cuda_rng, device)
    return results


def summarize(rows, tokens):
    if tuple(r['budget'] for r in rows) != tuple(ABBA) or any(r['tiles'] != 16 for r in rows):
        raise ValueError('incorrect remat budget order or backward tile count')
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
    exact = all(r['state_match_all_ranks'] for r in rows)
    return dict(order=list(ABBA), tiles=16, steady_ms=med, tok_s=[round(tokens*1000/t) for t in med],
                ratios_by_order=[med[0]/med[1],med[3]/med[2]], peak_gib=[r['peak_gib'] for r in rows],
                max_loss_gap=dl, max_train_arg_bpb_gap=db, state_match_all_ranks=exact,
                parity_ok=exact and max(dl,db)<=.005)
