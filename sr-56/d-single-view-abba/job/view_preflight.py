"""Exact, synthetic AttnRes gate and common peak-policy admission."""
import json
import time

import torch
import torch.distributed as dist

import model
from train_view import ABBA, STOCK, SQUEEZE, arm


def check(device, width, seed):
    gpu = device.type == 'cuda'
    if gpu and not model._HAS_TRITON:
        raise RuntimeError('CUDA view preflight requires the stock fused AttnRes')
    gen = torch.Generator(device=device).manual_seed(seed)
    def rand(shape, dtype):
        return torch.randn(shape, device=device, generator=gen).to(dtype).requires_grad_()
    def sync():
        if gpu:
            torch.cuda.synchronize(device)

    # Include arbitrary nonzero queries/cotangents, asymmetric dtypes, and a tail tile.
    checks = []
    for depth, nq in ((1, 1), (2, 3), (4, 3), (4, 1)):
        n = 137
        p = rand((n,width), torch.float32 if nq == 1 else torch.bfloat16)
        q = rand((width,) if nq == 1 else (3,1,width), torch.float32)
        bs = [rand((n,width), torch.bfloat16) for _ in range(depth)]
        dy = tuple(rand((n,width), torch.float32).detach() for _ in range(nq))

        def evaluate(view):
            with arm(view):
                sync()
                start = time.perf_counter()
                y = model._BLOCK_AR(bs,p,q,1e-6)
                ys = (y,) if nq == 1 else y
                sync()
                mid = time.perf_counter()
                grads = torch.autograd.grad(ys,(q,p,*bs),dy)
                sync()
                end = time.perf_counter()
                return tuple(t.detach() for t in (*ys,*grads)), ((mid-start)*1000, (end-mid)*1000)

        ref, _ = evaluate(None)  # unmodified production operator, not an arm label
        evaluate(SQUEEZE)        # warm up the candidate before measuring
        errs = torch.zeros(3,device=device)  # output, query grad, partial/history grads
        times = []
        for view in ABBA:
            actual, ms = evaluate(view)
            times.append(ms)
            for i,(a,b) in enumerate(zip(ref,actual,strict=True)):
                if a.shape != b.shape or a.dtype != b.dtype:
                    raise RuntimeError('AttnRes output/gradient metadata mismatch')
                group = 0 if i < nq else (1 if i == nq else 2)
                errs[group] = torch.maximum(errs[group], (a.float()-b.float()).abs().max())
        # A MAX collective need not propagate a NaN from a remote rank.
        errs.nan_to_num_(nan=float('inf'), posinf=float('inf'))
        elapsed = torch.tensor(times,device=device)
        if dist.is_initialized():
            dist.all_reduce(errs,op=dist.ReduceOp.MAX)
            dist.all_reduce(elapsed,op=dist.ReduceOp.MAX)
        maxima = errs.tolist()
        if not dist.is_initialized() or dist.get_rank() == 0:
            row = dict(device=device.type, depth=depth, nq=nq, width=width, n=n,
                       max_abs_output_query_state=maxima, order=list(ABBA),
                       max_rank_fwd_bwd_ms=elapsed.tolist())
            print('[view-op] '+json.dumps(row), flush=True)
        checks.append([depth, nq, maxima])
        if maxima != [0.,0.,0.]:  # also rejects NaN and infinity
            raise RuntimeError(f'AttnRes output or input gradient differs from stock: {maxima}')
    return checks


def select_policy(args, device, probe):
    """Admit a common checkpoint policy only when every tested view/rank fits."""
    import traceback
    policies = [(int(args.checkpoint_loop), int(args.split_checkpoint_loop))]
    if policies[0][0] and args.loop_passes == 1 and args.try_no_ckpt:
        policies.insert(0, (0, policies[0][1]))
    if (1, 1) in policies:
        policies.append((1, 0))
    report = not dist.is_initialized() or dist.get_rank() == 0
    # Allocate the tiny vote before a probe can exhaust device memory.
    vote = torch.empty(3, device=device)
    probes = []
    for ckpt, split in policies:
        args.checkpoint_loop, args.split_checkpoint_loop = ckpt, split
        for view in ((STOCK, SQUEEZE) if args.paired_replay else (None,)):
            peak = oom = fatal = 0.
            try:
                with arm(view):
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
            probes.append([ckpt, split, view, peak, int(oom), int(fatal)])
            if report:
                print(f'[view-admit] ckpt={ckpt} split={split} view={view} tiles=16 '
                      f'peak_alloc_gib={peak:.3f} oom={int(oom)} fatal={int(fatal)}', flush=True)
            if fatal:
                raise RuntimeError('peak preflight failed on at least one rank')
            if oom or peak > 62.:
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                break
        else:
            return probes
    raise RuntimeError('no common S2 policy fits with 18 GiB optimizer headroom')
