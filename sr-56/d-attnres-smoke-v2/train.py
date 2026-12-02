"""Stock Inkling 2 Mini (12L, D512, 32K, 1 pass), stock vs fused AttnRes (checkpointing fixed on).
Four independent, equal-step MuonH fits from identical weights and batches. This is
an activation-memory/step-time smoke test, not a recipe quality run. Final A is saved.
"""
import argparse
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
import shutil
from contextlib import ExitStack
import datetime
import statistics
import subprocess
import traceback
import sys
import threading
import queue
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
import nanotb_common as NC  # noqa: E402  # nanotb: data tokenizer lookup + per-step train_curve.jsonl logging

import abba_inkling as M  # noqa: E402
from ar_experiment import select_arm, verify_kernel


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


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
        if self.n == 0 or B % world or not 0 <= rank < world:
            raise ValueError('need a complete window and equal nonempty rank batches')
        rng = np.random.default_rng(data_seed)
        a = 1
        while self.n > 1:
            a = int(rng.integers(1, self.n))
            if math.gcd(a, self.n) == 1:
                break
        self.a, self.b = a, int(rng.integers(0, self.n))
        self.B, self.bl = B, B // world
        self.lo = rank * self.bl
        self.pin = bool(pin)
        self.pin_device = torch.cuda.current_device() if self.pin else None
        self.q = queue.Queue(maxsize=4)
        self.stop_ev = threading.Event()
        self.error = None
        self.step = start_step
        self._thr = threading.Thread(target=self._run, daemon=True)
        self._thr.start()

    def window(self, i):
        w = (self.a * (i % self.n) + self.b) % self.n
        return np.asarray(self.toks[w * self.T:(w + 1) * self.T], dtype=np.int64)

    def _run(self):
        try:
            if self.pin:
                torch.cuda.set_device(self.pin_device)
            self._produce()
        except Exception as exc:
            self.error = exc

    def _produce(self):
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
        deadline = time.monotonic() + 60
        while True:
            if self.error is not None:
                raise RuntimeError('batch producer failed') from self.error
            if not self._thr.is_alive() or time.monotonic() >= deadline:
                raise RuntimeError('batch producer stopped or timed out')
            try:
                ids, cu, mx, uniq = self.q.get(timeout=0.2)
                break
            except queue.Empty:
                pass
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
        self._thr.join(timeout=10.0)
        if self._thr.is_alive():
            raise RuntimeError('batch producer did not stop')


def _ce_chunk(h, W, tgt, w, inv_n, out):
    """Loss sum of one chunk of rows; writes d(loss)/d(logits) (bf16) into out."""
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
    """Mean next-token cross-entropy over weighted positions with the lm_head matmul fused in chunks: the f32 logits are
    never stored whole; the bf16 logit gradient is (N x V, 16.8 GB at 65536 x 128256), so the lm_head and hidden-state
    gradients are one matmul each. The lm_head gradient is returned through a side buffer (its all-reduce starts before
    the rest of the backward pass), the hidden-state gradient through autograd."""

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
NS_COEFFS = (3.4445, -4.7750, 2.0315)   # "simple"


def newton_schulz(G, steps=5, eps=1e-5):
    """Batched zeropower_via_newtonschulz5 (levanter.optim.util), G [n, r, c] f32 with r <= c."""
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P, U, lr):
    """levanter.optim.util.norm_preserving_update, per matrix of the stack P [n, r, c] (returns the new P)."""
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
        mats = [p for blk in model.layers for n, p in blk.named_parameters() if p.ndim == 2 and p.requires_grad]
        self.muon = mats
        self.buf = [torch.zeros_like(p) for p in mats]
        # batch matrices by orientation-normalized shape [r <= c]
        self.groups = {}
        for i, p in enumerate(mats):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)
        self.head = model.lm_head.weight
        self.h_mu, self.h_nu, self.t = torch.zeros_like(self.head), torch.zeros_like(self.head), 0
        # nanotb: route embed + 1-D norms/scales/queries + 3-D AttnRes/message queries and short-conv taps to Adam
        self.adam_params = [model.embed.weight] + [p for p in model.parameters() if p.ndim != 2 and p.requires_grad]
        n_all = sum(p.numel() for p in model.parameters() if p.requires_grad)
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
        """wait(group) blocks until the gradients of that group ("muon", "head", "adam") are all-reduced."""
        self.t += 1
        stats = {}
        # MuonH
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))   # nesterov: m * buf + g
        for key, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)
        # AdamH on lm_head
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        _adamh_c(self.head, gh, self.h_mu, self.h_nu, torch.tensor(lr, device=gh.device), self.b1, self.b2,
                 torch.tensor(1 - self.b1 ** self.t, device=gh.device), torch.tensor(1 - self.b2 ** self.t, device=gh.device),
                 self.eps)
        # Adam on embedding + norms + scales + queries + short-conv taps
        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


ARMS = ('stock', 'fused', 'fused', 'stock')
WARM, MEASURE = 2, 6
T, B = 32768, 16


def freeze_unused(model):
    # Leave the stock state_dict intact. At one pass these params have no grads;
    # stock MuonH foreach operations require a gradient for every grouped matrix.
    model.message_queries.requires_grad_(False)
    for block in model.layers:
        if block.is_loop_layer:
            for gate in (block.q_msg_gate, block.k_msg_gate, block.v_msg_gate, block.mlp_msg_gate):
                gate.requires_grad_(False)


def rank0(fn):
    status = [None]
    if dist.get_rank() == 0:
        try:
            fn()
        except Exception:
            status[0] = traceback.format_exc()
            traceback.print_exc()
    dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(status[0])


def sample_gpus(stop, samples):
    while not stop.is_set():
        try:
            rows = subprocess.check_output([
                'nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used',
                '--format=csv,noheader,nounits',
            ], text=True, timeout=5).strip().splitlines()
            samples.append([list(map(int, row.split(','))) for row in rows])
        except Exception as exc:
            samples.append(str(exc))
        stop.wait(1)


def all_busy(sample):
    return (isinstance(sample, list) and len(sample) == 8 and
            len({row[0] for row in sample}) == 8 and all(u > 0 and m > 0 for _, u, m in sample))


def main():
    args = parse()
    local = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 8 or int(os.environ['LOCAL_WORLD_SIZE']) != 8:
        raise RuntimeError('requires one node of eight GPU ranks')
    torch.cuda.set_device(local)
    device = torch.device('cuda', local)
    dist.init_process_group('nccl', device_id=device, timeout=datetime.timedelta(minutes=6))
    run_group(lambda: run(args, device), device)


def run_group(body, device):
    try:
        body()
        # Rank zero has finished writing and propagated its status before exit.
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def run(args, device):
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.backends.cuda.matmul.allow_tf32 = True
    rank0(lambda: clock.init(args.out))
    clock.init(args.out)  # other ranks initialize in-memory state only
    model = M.Inkling2Mini(dict(M.CONFIG, seq_len=T, loop_num_passes=1)).to(device)
    model.c['checkpoint_loop'] = True
    model.init_weights(args.seed)
    freeze_unused(model)
    initial = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    train_dir = args.data if os.path.isfile(os.path.join(args.data, 'tokens.bin')) else os.path.join(args.data, 'train')
    tokens = load_tokens(train_dir)
    global _ce_chunk_c, _adamh_c
    M.compile_blocks()
    _ce_chunk_c = torch.compile(_ce_chunk)
    _adamh_c = torch.compile(_adamh)

    gW = torch.zeros_like(model.lm_head.weight)
    w = torch.ones((B // world, T), device=device)
    w[:, -1] = 0
    w = w.flatten()
    # Fixed synthetic gate runs independently on every rank before measurements.
    kernel_err = verify_kernel(device)
    dist.all_reduce(kernel_err, op=dist.ReduceOp.MAX)
    if not torch.isfinite(kernel_err).all() or kernel_err[1] > 1:
        raise RuntimeError(f"AttnRes parity gate (max abs, max scaled): {kernel_err.tolist()}")
    records, samples = [], []
    for block, arm in enumerate(ARMS):
        model.load_state_dict(initial)
        opt = MuonH(model)
        loader = Loader(tokens, T, B, rank, world, 42 + args.seed)
        works = {k: [] for k in ('head', 'muon', 'adam')}
        emb = model.embed.weight
        reduced_rows = []

        def reduce_trunk():
            # Autograd hook firing order is not a collective ordering contract.
            # Queue the same parameter order on all ranks, in both arms.
            for group, params in [('muon', opt.muon), ('adam', opt.adam_params)]:
                for p in params:
                    grad = p.grad
                    if p is emb:
                        grad = grad.index_select(0, loader.uniq)
                        reduced_rows.append(grad)
                    works[group].append(dist.all_reduce(grad, op=dist.ReduceOp.AVG, async_op=True))

        def wait(group):
            for work in works[group]:
                work.wait()
            works[group].clear()
            if group == 'adam':
                emb.grad.index_copy_(0, loader.uniq, reduced_rows.pop())

        stop = threading.Event()
        block_samples = []
        sampler = threading.Thread(target=sample_gpus, args=(stop, block_samples), daemon=True)
        with ExitStack() as cleanup:
            cleanup.callback(loader.close)
            cleanup.enter_context(select_arm(M, arm))
            try:
                for step in range(WARM + MEASURE):
                    if step == WARM:
                        rank0(sampler.start)
                    batch_err = None
                    try:
                        ids, cu, _ = loader.next(device)
                    except Exception as exc:
                        batch_err = exc
                        traceback.print_exc()
                    # This readiness reduction is also the start barrier. If one
                    # producer fails, no peer enters a training collective alone.
                    ready = torch.tensor(int(batch_err is None), device=device)
                    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
                    if not ready.item():
                        raise RuntimeError('at least one rank failed to load its batch') from batch_err
                    torch.cuda.reset_peak_memory_stats()
                    before = clock.total()
                    clock.start()
                    h = model.hidden(ids, cu, T)
                    loss = ChunkedCE.apply(h, model.lm_head.weight, torch.roll(ids, -1), w, 8192, gW)
                    works['head'].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
                    loss.backward()
                    reduce_trunk()
                    model.lm_head.weight.grad = gW
                    opt.step(0.01, 0.004, wait)  # stock 0.5x LR, constant part of 4959-step schedule
                    model.zero_grad(set_to_none=True)
                    del h
                    # clock.stop broadcasts before its rank-0-only file append. Propagate
                    # append failures before any rank can enter the metric reductions.
                    err = None
                    try:
                        go = clock.stop()
                    except OSError as exc:
                        traceback.print_exc()
                        err = str(exc)
                    def check_clock():
                        if err is not None:
                            raise RuntimeError(err)
                    rank0(check_clock)
                    if not go:
                        raise RuntimeError('clock budget ended before complete ABBA')
                    dt = clock.total() - before
                    maxima = torch.tensor([dt, torch.cuda.max_memory_allocated() / 2**30], device=device, dtype=torch.float64)
                    dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
                    avg_loss = loss.detach()
                    dist.all_reduce(avg_loss, op=dist.ReduceOp.AVG)
                    ms, gib = maxima.tolist()
                    records.append(dict(block=block, arm=arm, step=step + 1, warmup=step < WARM,
                                        step_ms=1000 * ms, peak_allocated_gib=gib, loss=avg_loss.item(), clock_s=clock.total()))
                rank0(lambda: print('BLOCK', json.dumps(records[-1]), flush=True))
            finally:
                stop.set()
                if sampler.is_alive():
                    sampler.join(6)
                samples.append(block_samples)
                del opt

    def finish():
        from pathlib import Path
        out = Path(args.out)
        by_block = [records[i:i + WARM + MEASURE] for i in range(0, len(records), WARM + MEASURE)]
        gap = max(abs(a['loss'] - b['loss']) for bblock in by_block for a, b in zip(by_block[0], bblock))
        summary = {'world': world, 'passes': 1, 'checkpoint_loop': True, 'op_error': kernel_err.tolist(), 'batch': B, 'seq_len': T, 'order': ARMS,
                   'max_abs_matched_train_loss_delta': gap, 'all_8_busy': all(any(map(all_busy, block)) for block in samples), 'arms': {}}
        for arm in ('stock', 'fused'):
            rows = [r for r in records if r['arm'] == arm and not r['warmup']]
            ms = statistics.median(r['step_ms'] for r in rows)
            summary['arms'][arm] = dict(n=len(rows), median_ms=ms, tokens_s=B*T*1000/ms,
                                                  peak_gib=max(r['peak_allocated_gib'] for r in rows))
        (out/'abba.json').write_text(json.dumps(dict(summary=summary, steps=records, nvidia_smi=samples), indent=1))
        print('ABBA', json.dumps(summary), 'nvidia-smi', [next((s for s in b if all_busy(s)), b[:1]) for b in samples], flush=True)
        if not all(math.isfinite(r['loss']) for r in records) or gap > 0.005:
            raise RuntimeError('matched-loss smoke check failed; inspect abba.json')
        if not summary['all_8_busy']:
            print('WARNING: telemetry did not verify simultaneous use of all eight GPUs in each block', flush=True)
        torch.save(model.state_dict(), out/'model.pt')
        (out/'config.json').write_text(json.dumps({'model': model.c, 'args': vars(args)}))
        shutil.copy(NC.data_tokenizer(args.data if train_dir != args.data else os.path.dirname(train_dir)), out/'tokenizer.json')
        for row in by_block[-1]:
            NC.log_train_point(args.out, row['step'], row['loss'], train_seconds=row['clock_s'])
    rank0(finish)


if __name__ == '__main__':
    main()
