"""All-rank stock versus short backward-partial comparison; no training data used."""
import torch
import torch.distributed as dist
import inkling_attnres as ar


def check(device, width, seed):
    gen = torch.Generator(device=device).manual_seed(seed)
    def rand(shape, dtype):
        return torch.randn(shape, device=device, generator=gen).to(dtype).requires_grad_()
    errs = torch.zeros(3, device=device)
    original = ar.BWD_TILES
    try:
        for depth, nq in [(1,1),(2,3),(4,3),(4,1)]:
            n = 137  # crosses 128-row and 32-row boundaries with a partial last group
            p = rand((n,width),torch.float32 if nq==1 else torch.bfloat16)
            q = rand((width,) if nq==1 else (3,1,width),torch.float32)
            bs = [rand((n,width),torch.bfloat16) for _ in range(depth)]
            dy = tuple(rand((n,width),torch.float32).detach() for _ in range(nq))
            def evaluate(tiles):
                ar.BWD_TILES = tiles
                y = ar.block_attn_res(bs,p,q,1e-6); ys = (y,) if nq==1 else y
                return ys,torch.autograd.grad(ys,(q,p,*bs),dy)
            ya,ga = evaluate(16); yb,gb = evaluate(4)
            for a,b in zip(ya,yb):
                errs[0] = torch.maximum(errs[0], (a.detach()-b.detach()).abs().max())
            for a,b in zip(ga[1:],gb[1:]):
                errs[1] = torch.maximum(errs[1], (a.float()-b.float()).abs().max())
            errs[2] = torch.maximum(errs[2], (ga[0]-gb[0]).norm()/ga[0].norm().clamp_min(1e-8))
    finally:
        ar.BWD_TILES = original
    if dist.is_initialized():
        dist.all_reduce(errs,op=dist.ReduceOp.MAX)
    fwd,state,query = errs.tolist()
    if not dist.is_initialized() or dist.get_rank()==0:
        print(f'[tiles-op] output_abs={fwd} state_grad_abs={state} query_grad_relL2={query}',flush=True)
    if not torch.isfinite(errs).all().item() or fwd!=0. or state!=0. or query>1e-5:
        raise RuntimeError('backward scheduling failed device equivalence')


def select_policy(args, device, probe):
    """Admit a common checkpoint policy only when every tested schedule/rank fits."""
    import traceback
    policies = [(int(args.checkpoint_loop), int(args.split_checkpoint_loop))]
    if policies[0][0] and args.loop_passes == 1 and args.try_no_ckpt:
        policies.insert(0, (0, policies[0][1]))
    if (1, 1) in policies:
        policies.append((1, 0))
    report = not dist.is_initialized() or dist.get_rank() == 0
    old_tiles = ar.BWD_TILES
    # Allocate the tiny vote before a probe can exhaust device memory.
    vote = torch.empty(3, device=device)
    try:
        for ckpt, split in policies:
            args.checkpoint_loop, args.split_checkpoint_loop = ckpt, split
            for tiles in ((16, 4) if args.paired_replay else (16,)):
                ar.BWD_TILES = tiles
                peak = oom = fatal = 0.
                try:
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
                    print(f'[tiles-admit] ckpt={ckpt} split={split} tiles={tiles} '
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
    finally:
        ar.BWD_TILES = old_tiles
