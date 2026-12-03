"""Operator parity and saved-storage mechanism gate (no operator timing metric)."""
import json

import torch
import torch.distributed as dist
from torch.autograd.graph import saved_tensors_hooks
from torch.multiprocessing.reductions import StorageWeakRef

import model
from train_remat import STOCK, CANDIDATE, ABBA, arm, backend_calls


def check(device, width, seed):
    # At D1024, N128..512 give identical partitions on CPU AOT. N768 is
    # small relative to production N32768 but exercises the budget boundary.
    n, d = (768 if width == 1024 else 128), width
    gen = torch.Generator(device=device).manual_seed(seed)
    def rand(shape):
        return torch.randn(shape, device=device, generator=gen)
    xs = [(rand(s) * (s[-1]**-.5 if j in (2, 3, 4) else 1.)).requires_grad_()
          for j, s in enumerate(((n,d), (d,), (3*d,d), (3*d,d), (d,3*d), (4,1,d)))]
    seg = torch.arange(n, device=device) // (n//2)
    masks = [(seg[k:] == seg[:-k]).float()[:,None] for k in (1,2,3)]
    dy = rand((n,d))
    def key(t):
        return StorageWeakRef(t.untyped_storage())
    excluded = {key(t) for t in (*xs, *masks, dy)}

    def step(budget):
        saved = {}
        def pack(t):
            saved[key(t)] = t.untyped_storage().nbytes()
            return t.detach()
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            base = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
        with arm(budget, device):
            with saved_tensors_hooks(pack, lambda t: t):
                y = model._MLP_POST(*xs, *masks, 4., 25., 1e-6)
            grads = torch.autograd.grad(y, xs, dy)
        peak = None
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
            peak = torch.cuda.max_memory_allocated(device) - base
        size = sum(v for k, v in saved.items() if k not in excluded and k != key(y))
        # Bound retained device memory to one evaluation, no timing around copies.
        return tuple(t.detach().cpu() for t in (y,*grads)), size, peak

    step(STOCK); step(CANDIDATE)  # warm both forwards and lazy backwards
    warmed = [backend_calls[device.type, b] for b in (STOCK, CANDIDATE)]
    sizes, peaks, ref, exact = [], [], None, [True]*7
    for budget in ABBA:
        vals, size, peak = step(budget)
        sizes.append(size)
        peaks.append(peak)
        if ref is None:
            ref = vals
        for j,(a,b) in enumerate(zip(ref, vals, strict=True)):
            exact[j] &= a.dtype == b.dtype and torch.equal(a,b) and bool(torch.isfinite(b).all())
    reused = all(warmed) and warmed == [backend_calls[device.type, b] for b in (STOCK, CANDIDATE)]
    ok = torch.tensor([*exact, sizes[0] == sizes[3] and sizes[1] == sizes[2] < sizes[0], reused],
                      dtype=torch.int, device=device)
    if dist.is_initialized():
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
    flags = ok.tolist()
    if not dist.is_initialized() or dist.get_rank() == 0:
        print('[remat-op] '+json.dumps(dict(n=n, width=d, device=device.type, order=ABBA,
              rank0_noninput_saved_bytes=sizes, rank0_incremental_peak_bytes=peaks,
              all_ranks_exact_output_vjps=flags[:7],
              all_ranks_saved_reduction=flags[7], all_ranks_reused_warm_arms=flags[8])), flush=True)
    if not all(flags):
        raise RuntimeError('MLP output/VJP, saved-storage or callable reuse gate failed on at least one rank')
    return sizes


def select_policy(args, device, probe):
    """Admit a common checkpoint policy only when every tested budget/rank fits."""
    import traceback
    policies = [(int(args.checkpoint_loop), int(args.split_checkpoint_loop))]
    if policies[0][0] and args.loop_passes == 1 and args.try_no_ckpt:
        policies.insert(0, (0, policies[0][1]))
    if (1, 1) in policies:
        policies.append((1, 0))
    report = not dist.is_initialized() or dist.get_rank() == 0
    # Allocate the tiny vote before a probe can exhaust device memory.
    vote = torch.empty(3, device=device)
    for ckpt, split in policies:
        args.checkpoint_loop, args.split_checkpoint_loop = ckpt, split
        for budget in ((STOCK, CANDIDATE) if args.paired_replay else (None,)):
            peak = oom = fatal = 0.
            try:
                with arm(budget, device):
                    peak, _ = probe()
                if not (0. <= peak < float('inf')):
                    raise ValueError('invalid peak allocation')
            except torch.cuda.OutOfMemoryError:
                oom = 1.
            except Exception:
                traceback.print_exc()
                fatal = 1.
            vote[0], vote[1], vote[2] = peak, oom, fatal
            if dist.is_initialized():
                dist.all_reduce(vote, op=dist.ReduceOp.MAX)
            peak, oom, fatal = vote.tolist()
            if report:
                print(f'[remat-admit] ckpt={ckpt} split={split} budget={budget} tiles=16 '
                      f'peak_alloc_gib={peak:.3f} oom={int(oom)} fatal={int(fatal)}', flush=True)
            if fatal:
                raise RuntimeError('peak preflight failed on at least one rank')
            if oom or peak > 62.:
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                break
        else:
            return
    raise RuntimeError('no common S2 policy fits with 18 GiB optimizer headroom')
