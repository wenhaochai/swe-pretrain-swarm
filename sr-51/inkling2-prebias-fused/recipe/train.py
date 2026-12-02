"""Inkling 2 Mini (dense variant) + MuonH + TRAIN pre-bias softcap + Group D fused kernels on nanotb:

    torchrun --standalone --nproc_per_node=8 train.py --data <dir> --out <dir> --seed <int>

Protocol & recipe settings:
  data       32768-token windows cut from the concatenated train stream (BOS + ids + EOS per session); one linear
             permutation of the windows (Levanter permutation_type="linear"), read again in the same order once
             exhausted; 16 windows per step (2 per GPU). Causal within each document (new document after each EOS),
             5:1 sliding-window (1024) and full-attention layers, 3 passes over the middle 6 layers; loss on every
             position except the last of each window.
  head/init  Runtime TRAIN-only log-marginal prior b_v = log(count_TRAIN(v)+1) - mean added post-softcap
             (logits = softcap(h @ W_head^T) + b_v) so W_head learns pure PMI under sphere-retracted AdamH;
             independent lm_head initialization (seed + 10007) breaking Block 0 -> final_h self-token echo.
  optimizer  MuonH on 2-D block matrices, AdamH on lm_head, Adam on embedding + 1-D/3-D norms/scales/queries/sconv taps.
  schedule   peak lr 0.02 (MuonH, AdamH) and 0.008 (Adam) x lr_mult; constant for the first 20% of steps, then linear
             decay to 0 over the remaining 80% (4959 steps, --time_schedule 0 by default per equal-step protocol).
"""
from contextlib import contextmanager
import argparse
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import queue
import shutil
import sys
import threading
import time
import traceback


# Training process only; never installed by the separately loaded scoring model.
def guard_dev_opens(data):
    roots = tuple(os.path.realpath(os.path.join(root, "dev")) for root in (data, "/data"))

    def reject(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes)):
            return
        path = os.path.realpath(os.fsdecode(args[0]))
        if any(path == root or path.startswith(root + os.sep) for root in roots):
            raise PermissionError("dev input is forbidden during training: " + path)

    sys.addaudithook(reject)


if __name__ == "__main__":
    data_arg = argparse.ArgumentParser(add_help=False)
    data_arg.add_argument("--data", required=True)
    guard_dev_opens(data_arg.parse_known_args()[0].data)


import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
_PROC_T0 = time.perf_counter()
sys.path.insert(0, HERE)
sys.path.append("/task")
for _p in (os.environ.get("NANOTB_ROOT"), os.path.dirname(os.path.dirname(HERE)),
           os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)
from nanotb import clock  # noqa: E402

import model as M  # noqa: E402
from marginal import fit_bias  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.5")))
    ap.add_argument("--steps", type=int, default=4959)
    ap.add_argument("--batch", type=int, default=16)        # windows per step (global)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--time_schedule", type=int, default=int(os.environ.get("NANOTB_TIME_SCHEDULE", "0")))
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--step_wall_cap", type=float, default=float(os.environ.get("STEP_WALL_CAP", "8580")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--sparse_embed_reduce", type=int, default=1)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--wandb", default="")
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------------------- data
def load_tokens(split_dir):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"), allow_pickle=False)
    k = min(len(off), 64)
    assert (toks[off[:k, 0]] == M.BOS_ID).all() and (toks[off[:k, 1] - 1] == M.EOS_ID).all(), "expected BOS..EOS sessions"
    return toks, off


class Loader:
    """Background thread: for step s, this rank's windows perm[(s*B + j) % n], j in its slice of the global batch."""

    def __init__(self, toks, T, B, rank, world, data_seed, start_step=0):
        self.toks, self.T = toks, T
        self.n = len(toks) // T
        rng = np.random.default_rng(data_seed)
        while True:   # Levanter LinearPermutation: i -> (a i + b) mod n, a coprime with n
            a = int(rng.integers(1, self.n))
            if math.gcd(a, self.n) == 1:
                break
        self.a, self.b = a, int(rng.integers(0, self.n))
        self.B, self.bl = B, B // world
        self.lo = rank * self.bl
        self.q = queue.Queue(maxsize=4)
        self.step = start_step
        threading.Thread(target=self._run, daemon=True).start()

    def window(self, i):
        w = (self.a * (i % self.n) + self.b) % self.n
        return np.asarray(self.toks[w * self.T:(w + 1) * self.T], dtype=np.int64)

    def _run(self):
        s = self.step
        while True:
            allw = [self.window(s * self.B + j) for j in range(self.B)]
            ids = np.stack(allw[self.lo:self.lo + self.bl])
            uniq = torch.from_numpy(np.unique(np.concatenate(allw)))   # rows of the embedding with a gradient this step
            t = torch.from_numpy(ids)
            cu, mx = M.doc_boundaries(t)
            self.q.put((t.flatten().pin_memory(), cu.pin_memory(), mx, uniq.pin_memory()))
            s += 1

    def next(self, device):
        ids, cu, mx, uniq = self.q.get()
        self.uniq = uniq.to(device, non_blocking=True)
        return ids.to(device, non_blocking=True), cu.to(device, non_blocking=True), mx


# --------------------------------------------------------------------------------------------- loss (chunked CE)
def _ce_chunk(h, W, tgt, w, inv_n, out, bias, head_mode):
    """Loss sum of one chunk of rows; writes d(loss)/d(raw) (bf16) into out for logits = head_logits(raw, head_mode, bias)."""
    raw = (h @ W.t()).float()
    if head_mode == "tanh30":
        t = torch.tanh(raw * (1.0 / 30.0))
        logits = 30.0 * t + bias
        jac = 1.0 - t * t
    elif head_mode == "asym23":
        unit = torch.sigmoid((raw + 5.0) * (1.0 / 7.5))
        logits = 23.0 * unit + bias
        jac = (23.0 / 7.5) * unit * (1.0 - unit)
    elif head_mode == "linear":
        logits = raw + bias
        jac = None
    else:
        raise ValueError(f"unknown head_mode: {head_mode}")
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    p = p - torch.nn.functional.one_hot(tgt, logits.shape[1]).to(p.dtype)
    if jac is not None:
        p = p * jac
    out.copy_((p * (w * inv_n)[:, None]).to(torch.bfloat16))
    return loss


_ce_chunk_c = None


class ChunkedCE(torch.autograd.Function):
    """Mean next-token cross-entropy over weighted positions with the softcapped pre-bias lm_head fused in chunks:
    the f32 logits are never stored whole; the bf16 raw-logit gradient g = d(loss)/d(h @ W^T) is [N, V], so gW and gh
    remain one matmul each with zero extra memory."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out, bias, head_mode):
        W = W32.to(torch.bfloat16)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        f = _ce_chunk_c or _ce_chunk
        g = torch.empty(h.shape[0], W.shape[0], dtype=torch.bfloat16, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss += f(h[i:i + chunk], W, tgt[i:i + chunk], w[i:i + chunk], inv_n, g[i:i + chunk], bias, head_mode)
        gW_out.copy_(g.t() @ h)
        gh = g @ W
        del g
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None, None, None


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


def lr_factor(t, total, decay=0.8):
    """Levanter linear schedule, warmup 0, decay = int(0.8 * total) steps at the end, min_lr_ratio 0."""
    decay_steps = int(decay * total)
    stable = total - decay_steps
    if t < stable:
        return 1.0
    return max(0.0, 1.0 - (t - stable) / decay_steps)


# ----------------------------------------------------------------------------------------------------------- main
def flops_per_token(c, T, num_passes=None):
    """Forward FLOPs/token for Inkling 2 Mini at context T: (full-map convention, exact causal + sliding convention)."""
    D, I, L, H, KV, hd, V = c["hidden"], c["inter"], c["layers"], c["heads"], c["kv_heads"], c["head_dim"], c["vocab"]
    d_rel, rel_ext, sconv, gr = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"], c["loop_gate_rank"]
    loop_s, loop_e = c["loop_start"], c["loop_end"]
    n_passes = c["loop_num_passes"] if num_passes is None else int(num_passes)
    W = min(int(c["sliding_window_size"]), T)

    visit_indices = list(range(0, loop_s)) + list(range(loop_s, loop_e)) * n_passes + list(range(loop_e, L))
    n_full = sum(1 for i in visit_indices if (i + 1) % 6 == 0)
    n_slide = len(visit_indices) - n_full
    n_msg_visits = max(0, n_passes - 1) * (loop_e - loop_s)

    attn_proj = 2 * D * (H * hd + 2 * KV * hd + 2 * H * hd + H + H * d_rel) + 2 * H * d_rel * rel_ext
    sconv_post = 2 * sconv * (2 * D)
    sconv_kv_static = 2 * sconv * (2 * KV * hd)
    sconv_kv_dyn = sconv_kv_static + 2 * 2 * D * (KV * sconv)
    mlp = 2 * 3 * D * I
    msg_gate = 4 * 2 * (2 * D * gr + 2 * gr * D)

    w_eff = W - W * (W - 1) / (2.0 * T)
    attn_full_lev = 4 * T * (H * hd) + 3 * T * H
    attn_slide_lev = 4 * w_eff * (H * hd) + 3 * w_eff * H
    attn_full_causal = 4 * (T / 2.0) * (H * hd)
    attn_slide_causal = 4 * w_eff * (H * hd)

    backbone_dense = (
        n_slide * (attn_proj + sconv_kv_static + sconv_post + mlp)
        + n_full * (attn_proj + sconv_kv_dyn + sconv_post + mlp)
        + n_msg_visits * msg_gate
    )
    head = 2 * D * V
    lev = backbone_dense + n_full * attn_full_lev + n_slide * attn_slide_lev + head
    causal = backbone_dense + n_full * attn_full_causal + n_slide * attn_slide_causal + head
    return lev, causal


@contextmanager
def rank_zero_stage(rank, device, label):
    failed = torch.zeros((), dtype=torch.int32, device=device)
    try:
        yield rank == 0
    except Exception:
        if rank != 0:
            raise
        traceback.print_exc()
        failed.fill_(1)
    dist.broadcast(failed, src=0)
    if failed.item():
        raise RuntimeError(f"rank zero failed during {label}")


def main():
    args = parse()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True   # f32 matmuls are only the Newton-Schulz iterations
    T, B = args.seq_len, args.batch
    assert B % world == 0
    bl = B // world
    with rank_zero_stage(rank, device, "output directory") as write:
        if write:
            os.makedirs(args.out, exist_ok=True)
    clock.init(args.out)

    model = M.Inkling2Mini(dict(M.CONFIG, seq_len=T)).to(device)
    model.init_weights(args.seed)
    train_toks, train_offsets = load_tokens(os.path.join(args.data, "train"))
    with rank_zero_stage(rank, device, "fit TRAIN marginal") as write:
        if write:
            model.marginal_bias.copy_(fit_bias(train_toks, train_offsets, model.c["vocab"], args.seed))
    dist.broadcast(model.marginal_bias, src=0)

    opt = MuonH(model)
    c = model.c
    head_mode = c.get("head_mode", "linear")
    pc = model.param_counts()
    n_params = pc["total_params"]

    global _ce_chunk_c
    global _adamh_c
    if args.compile:
        M.compile_blocks()
        _ce_chunk_c = torch.compile(_ce_chunk)
        _adamh_c = torch.compile(_adamh)

    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed)
    gW = torch.zeros_like(model.lm_head.weight)
    group_of = {}
    for p in opt.muon:
        group_of[p] = "muon"
    for p in opt.adam_params:
        group_of[p] = "adam"
    works = {"muon": [], "head": [], "adam": []}

    emb = model.embed.weight
    emb_rows = {}

    def _reduce_hook(p):   # all-reduce each gradient as soon as autograd has it (overlaps the rest of the backward)
        if p is emb and args.sparse_embed_reduce:   # exact: rows absent from the global batch are zero on every rank
            idx = loader.uniq
            rows = p.grad.index_select(0, idx)
            emb_rows["v"] = (idx, rows)
            works["adam"].append(dist.all_reduce(rows, op=dist.ReduceOp.AVG, async_op=True))
            return
        works[group_of[p]].append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))

    for p in group_of:
        p.register_post_accumulate_grad_hook(_reduce_hook)

    def wait(group):
        for wk in works[group]:
            wk.wait()
        works[group] = []
        if group == "adam" and emb_rows:
            idx, rows = emb_rows.pop("v")
            emb.grad.index_copy_(0, idx, rows)

    w_mask = torch.ones(bl, T, device=device)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()

    def fwd_bwd(ids, cu, mx):
        h = model.hidden(ids, cu, T)
        tgt = torch.roll(ids, -1)   # the last position of each window is masked, so the roll's wrap is unused
        loss = ChunkedCE.apply(h, model.lm_head.weight, tgt, w_mask, args.ce_chunk, gW, model.marginal_bias, head_mode)
        works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
        loss.backward()
        model.lm_head.weight.grad = gW
        return loss

    # warm-up (compilation): two steps, then restore the initial weights and optimizer state (not clocked)
    t_c = time.time()
    init_model = {k: v.clone() for k, v in model.state_dict().items()}
    for _ in range(2):
        ids, cu, mx = loader.next(device)
        fwd_bwd(ids, cu, mx)
        opt.step(0.0, 0.0, wait)
    torch.cuda.synchronize()
    model.load_state_dict(init_model)
    opt.buf = [b.zero_() for b in opt.buf]
    opt.h_mu.zero_(), opt.h_nu.zero_()
    opt.t = 0
    opt.adam = torch.optim.Adam(opt.adam_params, lr=0.0, betas=(opt.b1, opt.b2), eps=opt.eps, weight_decay=0.0,
                                fused=True)
    for p in model.parameters():
        p.grad = None
    del init_model
    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed)
    compile_s = time.time() - t_c

    lev_fpt, causal_fpt = flops_per_token(c, T)
    _, causal_fpt_1pass = flops_per_token(c, T, num_passes=1)
    peak = 989e12
    wb = None
    with rank_zero_stage(rank, device, "open training log") as write:
        if write:
            print(
                f"params total={n_params} ({n_params/1e6:.2f}M) embed+head={pc['embed_plus_head_params']} "
                f"({pc['embed_plus_head_params']/1e6:.2f}M) non_embed={pc['non_embed_params']} "
                f"({pc['non_embed_params']/1e6:.2f}M) active_non_embed={pc['active_non_embed_params']} "
                f"logical_non_embed={pc['logical_non_embed_activations']} ({pc['logical_non_embed_activations']/1e6:.2f}M) "
                f"head_mode={head_mode} indep_head={c.get('indep_head', False)} emb_sqrtD={c.get('emb_sqrtD', False)} "
                f"flops/tok@32K fwd={causal_fpt/1e6:.2f}M fwd+bwd={3*causal_fpt/1e6:.2f}M "
                f"(1-pass fwd+bwd={3*causal_fpt_1pass/1e6:.2f}M, loop_mult={causal_fpt/causal_fpt_1pass:.3f}x), "
                f"compile+warmup {compile_s:.0f}s, {B}x{T} tokens/step, steps {args.steps}, lr_mult {args.lr_mult}",
                flush=True,
            )
            if args.wandb:
                try:
                    import wandb
                    wb = wandb.init(project="nanotb", name=args.wandb, config=vars(args),
                                    mode=os.environ.get("NANOTB_WANDB_MODE", "offline"))
                except Exception as e:
                    print("wandb off:", e, flush=True)
            logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1)

    budget = clock.budget_seconds()
    # Reserve 240 s for checkpoint + 495-session Inkling scoring when NANOTB_BUDGET_SECONDS is finite,
    # and guard equal-step runs against the 9000 s worker wall timeout via --step_wall_cap (default 8580 s).
    env_b = os.environ.get("NANOTB_BUDGET_SECONDS")
    sr_loop_cap = None
    if env_b is not None and math.isfinite(float(env_b)):
        sr_loop_cap = max(5.0, float(env_b) - (time.perf_counter() - _PROC_T0) - 240.0)
        budget = min(budget, sr_loop_cap)
    wall_cap = args.step_wall_cap if args.step_wall_cap > 0 else None

    peak_lr, peak_alr = 0.02 * args.lr_mult, 0.008 * args.lr_mult
    step, losses, _train_curve = 0, [], []
    last_t = 0.0
    target_steps = min(args.steps, args.max_steps) if args.max_steps else args.steps
    prof = None
    while True:
        if args.profile and step == args.profile:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
            prof.__enter__()
        if prof is not None and step == args.profile + 3:
            prof.__exit__(None, None, None)
            if rank == 0:
                print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=45, max_name_column_width=90), flush=True)
                prof.export_chrome_trace(os.path.join(args.out, "trace.json"))
            break
        ids, cu, mx = loader.next(device)
        clock.start()
        t_eff = step
        if args.time_schedule and math.isfinite(budget) and budget > 0:
            t_eff = max(step, args.steps * clock.total() / budget)
        f = lr_factor(t_eff, args.steps)
        loss = fwd_bwd(ids, cu, mx)
        st = opt.step(peak_lr * f, peak_alr * f, wait)
        for p in model.parameters():
            p.grad = None
        step += 1
        go = clock.stop()
        if sr_loop_cap is not None or wall_cap is not None:
            hit_sr = sr_loop_cap is not None and clock.total() >= sr_loop_cap
            hit_wall = wall_cap is not None and (time.perf_counter() - _PROC_T0) >= wall_cap
            stop_flag = torch.tensor([1 if (hit_sr or hit_wall) else 0], dtype=torch.int32, device=device)
            dist.broadcast(stop_flag, src=0)
            if stop_flag.item():
                go = False
        ld = loss.detach()
        losses.append(ld)
        if rank == 0:
            _train_curve.append((step, clock.total(), ld))
        if step % args.log_every == 0 or step <= 3:
            with rank_zero_stage(rank, device, "training log") as write:
                if write:
                    ls = torch.stack(losses).float()
                    dist_t = clock.total() - last_t
                    n_steps = len(losses)
                    last_t = clock.total()
                    dt = dist_t / n_steps
                    rec = {"step": step, "loss": ls.mean().item(), "lr_factor": f, "t_eff": t_eff, "step_s": dt,
                           "clock_s": clock.total(), "tok_s": B * T / dt,
                           "mfu_levanter": lev_fpt * 3 * B * T / dt / (world * peak),
                           "mfu_causal": causal_fpt * 3 * B * T / dt / (world * peak),
                           **{k: v.item() for k, v in st.items()}}
                    print(json.dumps(rec), flush=True)
                    logf.write(json.dumps(rec) + "\n")
                    if wb:
                        wb.log({f"train/{k}": v for k, v in rec.items()}, step=step)
            losses = []
        if not go or step >= target_steps:
            break

    train_s = clock.total()
    with rank_zero_stage(rank, device, "checkpoint") as write:
        if write:
            curve_path = os.path.join(args.out, "train_curve.jsonl")
            with open(curve_path, "w") as cf:
                for s_, ts_, ls_ in _train_curve:
                    cf.write(json.dumps({"step": int(s_), "train_seconds": round(float(ts_), 3), "train_loss": float(ls_.item())}) + "\n")
            torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
            json.dump({"model": c, "args": vars(args)}, open(os.path.join(args.out, "config.json"), "w"), indent=1)
            shutil.copy(os.path.join(args.data, "tokenizer", "tokenizer.json"), os.path.join(args.out, "tokenizer.json"))
            summ = {
                "steps": step,
                "train_seconds": train_s,
                "step_s_mean": train_s / max(step, 1),
                "compile_s": compile_s,
                "lr_mult": args.lr_mult,
                "head_mode": head_mode,
                "indep_head": bool(c.get("indep_head", False)),
                "emb_sqrtD": bool(c.get("emb_sqrtD", False)),
                **pc,
                "flops_per_token_fwd": causal_fpt,
                "flops_per_token_fwd_bwd": 3 * causal_fpt,
                "flops_per_token_1pass_fwd_bwd": 3 * causal_fpt_1pass,
                "loop_compute_multiplier": causal_fpt / causal_fpt_1pass,
            }
            json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
            print("SUMMARY", json.dumps(summ), flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and wb:
        wb.summary.update(summ)
        wb.finish()


if __name__ == "__main__":
    main()
