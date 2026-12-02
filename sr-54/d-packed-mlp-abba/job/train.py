"""One stock MuonH trajectory; compare stock (A) and forward-only packed MLP (B).

CUDA production: torchrun --standalone --nproc_per_node=8 train.py --data DIR --out DIR.
The exact gate compares *local*, unreduced gradients so rank errors cannot cancel.
Timings apply only to this shared, ordered reduction path, not to a hook-overlapped trainer.
"""
import argparse
import datetime
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import queue
import shutil
import signal
import sys
import threading
import time

import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE)),
           os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)
from nanotb import clock  # noqa: E402
import nanotb_common as NC  # noqa: E402

import model as M  # noqa: E402
import inkling_sconv  # noqa: E402
import inkling_ckpt  # noqa: E402
import inkling_packed_mlp_control as packed

inkling_sconv.patch(M)
inkling_ckpt.patch(M)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.5")))
    ap.add_argument("--steps", type=int, default=4959)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=32)
    ap.add_argument("--sparse_embed_reduce", type=int, default=1)
    ap.add_argument("--train_seconds", type=float, default=float(os.environ.get("TRAIN_SECONDS", "320")))
    ap.add_argument("--ar_ab", type=int, default=1, help="steps per counterbalanced block")
    ap.add_argument("--warmup_cycles", type=int, default=1)
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------------------- data
def load_tokens(split_dir):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    k = min(len(off), 64)
    assert (toks[off[:k, 0]] == M.BOS_ID).all() and (toks[off[:k, 1] - 1] == M.EOS_ID).all(), "expected BOS..EOS sessions"
    return toks


class Loader:
    """Background thread: for step s, this rank's windows perm[(s*B + j) % n], j in its slice of the global batch."""

    def __init__(self, toks, T, B, rank, world, data_seed, start_step=0, pin=True):
        self.toks, self.T = toks, T
        self.n = len(toks) // T
        rng = np.random.default_rng(data_seed)
        while True:
            a = int(rng.integers(1, self.n))
            if math.gcd(a, self.n) == 1:
                break
        self.a, self.b = a, int(rng.integers(0, self.n))
        self.B, self.bl = B, B // world
        self.lo = rank * self.bl
        self.pin = bool(pin)
        self.q = queue.Queue(maxsize=4)
        self.stop_ev = threading.Event()
        self.step = start_step
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def window(self, i):
        w = (self.a * (i % self.n) + self.b) % self.n
        return np.asarray(self.toks[w * self.T:(w + 1) * self.T], dtype=np.int64)

    def _run(self):
        s = self.step
        while not self.stop_ev.is_set():
            allw = [self.window(s * self.B + j) for j in range(self.B)]
            ids = np.stack(allw[self.lo:self.lo + self.bl])
            uniq = torch.from_numpy(np.unique(np.concatenate(allw)))
            t = torch.from_numpy(ids)
            cu, mx = M.doc_boundaries(t)
            item = (
                t.flatten().pin_memory() if self.pin else t.flatten(),
                cu.pin_memory() if self.pin else cu,
                mx,
                uniq.pin_memory() if self.pin else uniq,
            )
            while not self.stop_ev.is_set():
                try:
                    self.q.put(item, timeout=0.1)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device):
        ids, cu, mx, uniq = self.q.get()
        nb = self.pin and device.type == "cuda"
        self.uniq = uniq.to(device, non_blocking=nb)
        return ids.to(device, non_blocking=nb), cu.to(device, non_blocking=nb), mx

    def close(self):
        self.stop_ev.set()
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        self._thr.join(timeout=2.0)


# --------------------------------------------------------------------------------------------- loss (chunked CE)
def _ce_chunk(h, W, tgt, w, inv_n, out):
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p = p - torch.nn.functional.one_hot(tgt, logits.shape[1]).to(p.dtype)
    out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
    return loss


_ce_chunk_c = None


class ChunkedCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        f = _ce_chunk_c or _ce_chunk
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += f(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk])
        gW_out.copy_(g.t() @ h)
        gh = g @ W
        del g
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None


# ------------------------------------------------------------------------------------------------------ optimizer
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps=5, eps=1e-5):
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P, U, lr):
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads, max_norm):
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm, max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


class MuonH:
    def __init__(self, model, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-20, max_grad_norm=1.0):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        mats = [p for blk in model.layers for n, p in blk.named_parameters() if p.ndim == 2]
        self.muon = mats
        self.buf = [torch.zeros_like(p) for p in mats]
        self.groups = {}
        for i, p in enumerate(mats):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)
        self.head = model.lm_head.weight
        self.h_mu, self.h_nu, self.t = torch.zeros_like(self.head), torch.zeros_like(self.head), 0
        self.adam_params = [model.embed.weight] + [p for p in model.parameters() if p.ndim != 2]
        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == n_all
        self.adam = torch.optim.Adam(self.adam_params, lr=0.0, betas=(beta1, beta2), eps=eps, weight_decay=0.0,
                                     fused=model.embed.weight.is_cuda)

    def state_dict(self):
        return {"buf": self.buf, "h_mu": self.h_mu, "h_nu": self.h_nu, "t": self.t, "adam": self.adam.state_dict()}

    def load_state_dict(self, sd):
        torch._foreach_copy_(self.buf, sd["buf"])
        self.h_mu.copy_(sd["h_mu"]), self.h_nu.copy_(sd["h_nu"])
        self.t = sd["t"]
        self.adam.load_state_dict(sd["adam"])

    @torch.no_grad()
    def step(self, lr, adam_lr, wait=lambda group: None):
        self.t += 1
        stats = {}
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))
        for key, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        _adamh_c(self.head, gh, self.h_mu, self.h_nu, torch.tensor(lr, device=gh.device), self.b1, self.b2,
                 torch.tensor(1 - self.b1 ** self.t, device=gh.device),
                 torch.tensor(1 - self.b2 ** self.t, device=gh.device),
                 self.eps)
        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


def lr_factor(t, total, decay=0.8):
    decay_steps = int(decay * total)
    stable = total - decay_steps
    if t < stable:
        return 1.0
    return max(0.0, 1.0 - (t - stable) / decay_steps)



def packed_stage(stock, do_compile):
    # patch() sets both globals. Restore the owner entry points, keeping only the
    # stage callable; every other stage and the model parameters remain shared.
    original = M._mlp_and_sconv
    try:
        packed.patch(M)
        fn = M._MLP_POST
        return torch.compile(fn) if do_compile else fn
    finally:
        M._MLP_POST, M._mlp_and_sconv = stock, original


def preflight(model, stages, do_compile, fwd_bwd):
    """No optimizer updates and no collectives inside either forward/backward.

    The real output-head gradient is written by ChunkedCE, not by autograd.
    fwd_bwd attaches it before this snapshot. Keep the reference in host memory
    (the scratch head is reused), and compare before averaging across ranks.
    """
    named = list(model.named_parameters())
    M._MLP_POST = stages['A']
    la = fwd_bwd().item()
    expected = {name: p.grad.detach().to('cpu', copy=True) for name, p in named if p.grad is not None}
    if len(expected) != len(named) or not math.isfinite(la):
        raise RuntimeError('stock preflight missing required optimizer gradients or nonfinite loss')
    model.zero_grad(set_to_none=True)

    def compare(arm):
        mismatch = []
        loss_equal = False
        checked = 0
        error = None
        try:
            if arm == 'B':
                stages['B'] = packed_stage(stages['A'], do_compile)
            M._MLP_POST = stages[arm]
            loss_equal = la == fwd_bwd().item()
            for name, p in named:
                # No tolerances; checking finite also disallows matching infinities.
                if p.grad is None:
                    mismatch.append(name)
                    continue
                checked += 1
                actual = p.grad.detach().cpu()
                if not torch.equal(actual, expected[name]) or not torch.isfinite(actual).all().item():
                    mismatch.append(name)
        except Exception as exc:
            error = f'{type(exc).__name__}: {str(exc)[:1000]}'
        finally:
            model.zero_grad(set_to_none=True)
            M._MLP_POST = stages['A']
        local = dict(rank=dist.get_rank(), loss_equal=loss_equal, gradients_checked=checked,
                     bad_gradients=mismatch, error=error)
        reports = [None] * dist.get_world_size()
        dist.all_gather_object(reports, local)
        loss_ok = all(r['loss_equal'] for r in reports)
        grad_ok = all(r['gradients_checked'] == len(named) and not r['bad_gradients'] and not r['error']
                      for r in reports)
        return dict(passed=loss_ok and grad_ok, loss_equal=loss_ok, gradients_equal=grad_ok,
                    gradients_checked=min(r['gradients_checked'] for r in reports), by_rank=reports)

    gate = compare('B')
    if not gate['passed']:
        # Diagnostic only: an imperfect A/A replay never excuses an A/B mismatch.
        gate['stock_replay'] = compare('A')
    return gate


def reduce_grads(opt, uniq, use_cuda):
    """Fixed Muon/head/Adam order AFTER backward, independent of autograd scheduling.

    Coalesce small tensors in bounded buckets; reduce large individual tensors
    (notably the output head) in place. uniq contains the GLOBAL window union.
    """
    op = dist.ReduceOp.AVG if use_cuda else dist.ReduceOp.SUM

    def average(x):
        dist.all_reduce(x, op=op)
        if not use_cuda:
            x.div_(dist.get_world_size())

    def flush(bucket):
        if len(bucket) == 1:
            average(bucket[0])
        elif bucket:
            flat = torch.cat([g.reshape(-1) for g in bucket])
            average(flat)
            offset = 0
            for g in bucket:
                g.copy_(flat.narrow(0, offset, g.numel()).view_as(g))
                offset += g.numel()

    embed = opt.adam_params[0]
    for params in (opt.muon, [opt.head], opt.adam_params):
        bucket, size = [], 0
        for p in params:
            g = p.grad
            if p is embed and uniq is not None:
                flush(bucket)
                bucket, size = [], 0
                rows = g.index_select(0, uniq)
                average(rows)
                g.index_copy_(0, uniq, rows)
                continue
            if size + g.numel() > (1 << 22):
                flush(bucket)
                bucket, size = [], 0
            bucket.append(g)
            size += g.numel()
        flush(bucket)


def write_json(out, name, data):
    with open(os.path.join(out, name), 'w') as f:
        json.dump(data, f, indent=1, allow_nan=False)


def main():
    args = parse()
    T, B = args.seq_len, args.batch
    if min(T, B, args.steps, args.ce_chunk, args.ar_ab, args.warmup_cycles, args.log_every) < 1 or args.max_steps < 0:
        raise ValueError('positive dimensions, schedule, log interval and warmup required')
    use_cuda = torch.cuda.is_available()
    timeout = datetime.timedelta(minutes=10)
    if use_cuda:
        local = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local)
        device = torch.device('cuda', local)
        dist.init_process_group('nccl', device_id=device, timeout=timeout)
        import inkling_attnres
        import inkling_attn_fused
        M._BLOCK_AR = inkling_attnres.block_attn_res
        M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused
        torch.backends.cuda.matmul.allow_tf32 = True
        if (dist.get_world_size(), B, T) != (8, 8, 32768):
            raise ValueError('production requires 8 ranks, global batch 8, T=32768')
    else:
        device = torch.device('cpu')
        dist.init_process_group('gloo', timeout=timeout)
    rank, world = dist.get_rank(), dist.get_world_size()
    if B % world:
        raise ValueError('batch must be divisible by world size')
    clock.init(args.out)
    model = M.Inkling2Mini(dict(M.CONFIG, seq_len=T)).to(device)
    model.init_weights(args.seed)
    opt = MuonH(model)
    do_compile = bool(args.compile and use_cuda)
    global _ce_chunk_c, _adamh_c
    if do_compile:
        _ce_chunk_c = torch.compile(_ce_chunk)
        _adamh_c = torch.compile(_adamh)
        M.compile_blocks()
    stages = {'A': M._MLP_POST}
    gW = torch.zeros_like(model.lm_head.weight)
    mask = torch.ones(B // world, T, device=device)
    mask[:, -1] = 0
    mask = mask.flatten()
    train_toks = load_tokens(os.path.join(args.data, 'train'))
    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed, pin=use_cuda)
    ids, cu, _ = loader.next(device)

    def fwd_bwd():
        h = model.hidden(ids, cu, T)
        loss = ChunkedCE.apply(h, model.lm_head.weight, torch.roll(ids, -1), mask, args.ce_chunk, gW)
        loss.backward()
        model.lm_head.weight.grad = gW
        return loss.detach()

    stop = False

    def request_stop(_signal, _frame):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    gate = preflight(model, stages, do_compile, fwd_bwd)
    passed = gate['passed']
    if rank == 0:
        write_json(args.out, 'preflight.json', gate)
        print(f"exact real-input A/B gate: passed={passed}, gradients={gate['gradients_checked']}; "
              + ('timing enabled' if passed else f"stock only; A/A passed={gate['stock_replay']['passed']}"), flush=True)
        log = open(os.path.join(args.out, 'train_log.jsonl'), 'w', buffering=1)
        open(os.path.join(args.out, 'train_curve.jsonl'), 'w').close()

    cycle_len = 4 * args.ar_ab
    warmup_len = args.warmup_cycles * cycle_len
    target = min(args.steps, args.max_steps or args.steps)
    pairs, pending = [], []
    for index in range(target):
        # Gate never stepped the optimizer or advanced this batch: reuse it at step 1.
        if index:
            ids, cu, _ = loader.next(device)
        step = index + 1
        warmup = index < warmup_len
        rel = index if warmup else index - warmup_len
        order = 'ABBA' if rel // cycle_len % 2 == 0 else 'BAAB'
        arm = order[rel % cycle_len // args.ar_ab] if passed else 'A'
        phase = ('warmup' if warmup else 'measure') if passed else 'stock_only'
        M._MLP_POST = stages[arm]
        f = lr_factor(index, args.steps)
        # Align starts (incl. any previous rank-0 logging), exclude loader wait.
        dist.barrier()
        clock.start()
        t0 = time.perf_counter()
        loss = fwd_bwd()
        reduce_grads(opt, loader.uniq if args.sparse_embed_reduce else None, use_cuda)
        opt.step(0.02 * args.lr_mult * f, 0.008 * args.lr_mult * f)
        model.zero_grad(set_to_none=True)
        if use_cuda:
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        go = clock.stop()
        dt = torch.tensor(elapsed, device=device, dtype=torch.float64)
        dist.all_reduce(dt, op=dist.ReduceOp.MAX)
        dist.all_reduce(loss)
        loss.div_(world)
        if rank == 0:
            sec = dt.item()
            row = dict(step=step, arm=arm, phase=phase, rank_max_step_s=sec, lr_factor=f,
                       clock_s=clock.total(), loss=loss.item())
            log.write(json.dumps(row, allow_nan=False) + '\n')
            NC.log_train_point(args.out, step, row['loss'], train_seconds=row['clock_s'])
            if step <= 4 or step % args.log_every == 0:
                print(json.dumps(row), flush=True)
            if phase == 'measure':
                pending.append(row)
                if len(pending) == cycle_len:
                    a, b = (float(np.mean([r['rank_max_step_s'] for r in pending if r['arm'] == key])) for key in 'AB')
                    pairs.append(dict(order=order, steps=[r['step'] for r in pending], A_s=a, B_s=b, speedup=a / b))
                    pending.clear()
        end = torch.tensor(int(stop or not go or (rank == 0 and clock.total() >= args.train_seconds)), device=device)
        dist.all_reduce(end, op=dist.ReduceOp.MAX)
        if end.item():
            break
    loader.close()
    if rank == 0:
        log.close()
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(args.out, 'model.pt'))
        write_json(args.out, 'config.json', dict(model=model.c, args=vars(args)))
        shutil.copy(NC.data_tokenizer(args.data), os.path.join(args.out, 'tokenizer.json'))
        abba = dict(complete_cycles=len(pairs), discarded_tail_steps=len(pending), pairs=pairs,
                    warmup_steps=min(step, warmup_len) if passed else 0,
                    median_speedup=float(np.median([p['speedup'] for p in pairs])) if pairs else None,
                    reduction='shared fixed-order bucketed gradient averaging after backward')
        write_json(args.out, 'abba.json', abba)
        summary = dict(steps=step, train_seconds=clock.total(), gate_passed=passed,
                       world_size=world, batch=B, seq_len=T, complete_cycles=len(pairs),
                       discarded_tail_steps=len(pending), median_speedup=abba['median_speedup'], **model.param_counts())
        if pairs:
            summary.update({f'{arm}_median_cycle_ms': 1000 * float(np.median([p[arm + '_s'] for p in pairs]))
                            for arm in 'AB'})
        if not passed:
            summary['stock_replay_passed'] = gate['stock_replay']['passed']
        write_json(args.out, 'summary.json', summary)
        print('SUMMARY', json.dumps(summary), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
