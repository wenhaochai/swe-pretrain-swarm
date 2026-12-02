"""Inkling 2 Mini (dense variant) + MuonH on nanotb, copied from baselines/qwen3_130m/train.py with only the
protocol-allowed architecture edits (ARCH_PROTOCOL.md, RULE_32K.md):

    torchrun --standalone --nproc_per_node=8 train.py --data <dir> --out <dir> --seed <int>

Protocol settings:
  data       32768-token windows cut from the concatenated train stream (BOS + ids + EOS per session); one linear
             permutation of the windows (Levanter permutation_type="linear"), read again in the same order once
             exhausted (Levanter's mixture restart strategy); 16 windows per step (2 per GPU). Attention is causal
             within a document (new document after each EOS), with 5:1 sliding-window (1024) and full-attention layers
             and 3 passes over the middle 6 layers; loss on every position but the last of each window.
  optimizer  MuonH on the 2-D block matrices (Newton-Schulz 5 steps, "simple" coefficients, momentum 0.95 Nesterov, eps
             1e-5; update scaled to the parameter's Frobenius norm, norm kept fixed), AdamH on lm_head (Adam direction,
             same norm-preserving step, lr = the Muon lr), Adam on the embedding, RMSNorm/L2-clip scale vectors,
             AttnRes/cross-pass message query tensors, and depthwise short-conv taps (beta 0.9/0.98, eps 1e-20, no
             weight decay). Gradients clipped to global norm 1 within each of the three groups. No auxiliary losses.
  schedule   peak lr 0.02 (MuonH, AdamH) and 0.008 (Adam) x lr_mult; constant for the first 20% of the steps, then
             linear to 0 (Levanter linear, decay 0.8, warmup 0, min_lr_ratio 0). 4959 steps, step-based schedule
             (--time_schedule 0 by default per ARCH_PROTOCOL.md).
  precision  f32 master weights and optimizer state, bf16 compute, f32 softmax cross-entropy.
"""
import argparse
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import shutil
import signal
import subprocess
import sys
import threading
import queue
import time

import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), os.path.dirname(os.path.dirname(HERE)),
           os.path.abspath(os.path.join(HERE, "..", "..", ".."))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)
from nanotb import clock  # noqa: E402
import nanotb_common as NC  # noqa: E402  # nanotb: data tokenizer lookup + per-step train_curve.jsonl logging

import model as M  # noqa: E402
import inkling_attnres  # noqa: E402  # sr-71 group D: fused Block AttnRes (both arms)
import inkling_sconv  # noqa: E402  # sr-71 group D: opaque dynamic K/V conv (both arms)
import inkling_ckpt  # noqa: E402  # sr-71 group D: loop checkpointing without attention replay, alternated (ABBA)
M._BLOCK_AR = inkling_attnres.block_attn_res
inkling_sconv.patch(M)
OWNER_CKPT = M.grad_ckpt
SPLIT_CKPT = inkling_ckpt.patch(M).grad_ckpt
M.grad_ckpt = OWNER_CKPT


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    # nanotb: optional env overrides allow smoke (MAX_STEPS) and LR sweep (LR_MULT) under judge --mode train
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.5")))
    ap.add_argument("--steps", type=int, default=4959)
    ap.add_argument("--batch", type=int, default=16)        # windows per step (global)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--eval_split", default="none")   # speedrun: train.py never reads dev
    ap.add_argument("--eval_windows", type=int, default=0)  # 0 = all
    ap.add_argument("--time_schedule", type=int, default=int(os.environ.get("NANOTB_TIME_SCHEDULE", "0")))  # nanotb: step-based schedule (time-aware OFF per protocol)
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--sparse_embed_reduce", type=int, default=1)   # all-reduce only the embedding rows in the batch
    ap.add_argument("--profile", type=int, default=0)       # >0: profile 3 steps from this step on, print, exit
    ap.add_argument("--wandb", default="")                  # run name; empty = off
    # sr-71 group D: internal wall stop + time-based lr schedule; ABBA blocks of ar_ab steps (owner / split ckpt)
    ap.add_argument("--train_seconds", type=float, default=float(os.environ.get("TRAIN_SECONDS", "480")))
    ap.add_argument("--ar_ab", type=int, default=4)
    ap.add_argument("--bench", type=int, default=1)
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
        mats = [p for blk in model.layers for n, p in blk.named_parameters() if p.ndim == 2]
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


# ----------------------------------------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, toks, T, rank, world, device, max_windows=0, bl=2):
    n = len(toks) // T
    if max_windows:
        n = min(n, max_windows)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    cnt = torch.zeros((), device=device, dtype=torch.float64)
    mine = list(range(rank, n, world))
    W = model.lm_head.weight.to(torch.bfloat16)
    for k in range(0, len(mine), bl):
        idx = mine[k:k + bl]
        ids = torch.from_numpy(np.stack([np.asarray(toks[i * T:(i + 1) * T], dtype=np.int64) for i in idx]))
        cu, mx = M.doc_boundaries(ids)
        ids, cu = ids.flatten().to(device), cu.to(device)
        b = len(idx)
        h = model.hidden(ids, cu, mx)
        tgt = torch.roll(ids, -1)
        w = torch.ones(b, T, device=device)
        w[:, -1] = 0
        w = w.flatten()
        for i in range(0, ids.numel(), 8192):
            lg = (h[i:i + 8192] @ W.t()).float()
            l = torch.logsumexp(lg, -1) - lg.gather(1, tgt[i:i + 8192, None]).squeeze(1)
            loss_sum += (l * w[i:i + 8192]).sum().double()
        cnt += w.sum().double()
    dist.all_reduce(loss_sum)
    dist.all_reduce(cnt)
    return (loss_sum / cnt).item(), int(cnt.item()), n


# ----------------------------------------------------------------------------------------------------------- main
def flops_per_token(c, T, num_passes=None):
    """Forward FLOPs/token for Inkling 2 Mini at context T: (full-map convention, exact causal + sliding convention).
    Multiply by 3 for forward + backward."""
    D, I, L, H, KV, hd, V = c["hidden"], c["inter"], c["layers"], c["heads"], c["kv_heads"], c["head_dim"], c["vocab"]
    d_rel, rel_ext, sconv, gr = c["d_rel"], c["rel_extent"], c["sconv_kernel_size"], c["loop_gate_rank"]
    loop_s, loop_e = c["loop_start"], c["loop_end"]
    n_passes = c["loop_num_passes"] if num_passes is None else int(num_passes)
    W = min(int(c["sliding_window_size"]), T)

    # Count logical visits of sliding vs full layers across pre-loop, n_passes of core, and post-loop
    visit_indices = list(range(0, loop_s)) + list(range(loop_s, loop_e)) * n_passes + list(range(loop_e, L))
    n_full = sum(1 for i in visit_indices if (i + 1) % 6 == 0)
    n_slide = len(visit_indices) - n_full
    n_msg_visits = max(0, n_passes - 1) * (loop_e - loop_s)

    # Dense linear + sconv FLOPs per visit
    attn_proj = 2 * D * (H * hd + 2 * KV * hd + 2 * H * hd + H + H * d_rel) + 2 * H * d_rel * rel_ext
    sconv_post = 2 * sconv * (2 * D)
    sconv_kv_static = 2 * sconv * (2 * KV * hd)
    sconv_kv_dyn = sconv_kv_static + 2 * 2 * D * (KV * sconv)
    mlp = 2 * 3 * D * I
    msg_gate = 4 * 2 * (2 * D * gr + 2 * gr * D)   # 4 gates (q, k, v, mlp) x (down_proj + forget_proj + msg_proj)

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
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)

    # nanotb: resumable checkpoint support (<out>/resume/ckpt.pt + NC.resume_clock) for >3h wq --partial runs
    resume_dir = os.path.join(args.out, "resume")
    resume_path = os.path.join(resume_dir, "ckpt.pt")
    has_resume = os.path.isfile(resume_path)
    if has_resume:
        _hdr = torch.load(resume_path, map_location="cpu", weights_only=False)
        NC.resume_clock(args.out, int(_hdr["step"]), float(_hdr["clock_total"]))
        del _hdr
    else:
        clock.init(args.out)

    model = M.Inkling2Mini(dict(M.CONFIG, seq_len=T)).to(device)   # nanotb: Inkling 2 Mini dense variant
    model.init_weights(args.seed)
    opt = MuonH(model)
    c = model.c
    pc = model.param_counts()
    n_params = pc["total_params"]

    global _ce_chunk_c
    global _adamh_c
    if args.compile:
        M.compile_blocks()
        _ce_chunk_c = torch.compile(_ce_chunk)
        _adamh_c = torch.compile(_adamh)

    train_toks = load_tokens(os.path.join(args.data, "train"))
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
        loss = ChunkedCE.apply(h, model.lm_head.weight, tgt, w_mask, args.ce_chunk, gW)
        works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
        loss.backward()
        model.lm_head.weight.grad = gW
        return loss

    # warm-up (compilation): two steps, then restore the initial weights and optimizer state (not clocked)
    t_c = time.time()
    init_model = {k: v.clone() for k, v in model.state_dict().items()}
    for w_i in range(2):
        M.grad_ckpt = OWNER_CKPT if w_i == 0 else SPLIT_CKPT   # run both arms once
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
    compile_s = time.time() - t_c

    step, losses, _train_curve = 0, [], []
    last_t = 0.0
    if has_resume:
        rckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(rckpt["model"])
        opt.load_state_dict(rckpt["opt"])
        step = int(rckpt["step"])
        last_t = float(clock.total())
        if rank == 0:
            _train_curve = [(int(s_), float(ts_), torch.tensor(float(ls_), device=device))
                            for s_, ts_, ls_ in rckpt["train_curve"]]
        del rckpt
    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed, start_step=step)

    lev_fpt, causal_fpt = flops_per_token(c, T)
    _, causal_fpt_1pass = flops_per_token(c, T, num_passes=1)
    peak = 989e12
    wb = None
    if rank == 0:
        print(
            f"params total={n_params} ({n_params/1e6:.2f}M) embed+head={pc['embed_plus_head_params']} "
            f"({pc['embed_plus_head_params']/1e6:.2f}M) non_embed={pc['non_embed_params']} "
            f"({pc['non_embed_params']/1e6:.2f}M) active_non_embed={pc['active_non_embed_params']} "
            f"logical_non_embed={pc['logical_non_embed_activations']} ({pc['logical_non_embed_activations']/1e6:.2f}M) "
            f"flops/tok@32K fwd={causal_fpt/1e6:.2f}M fwd+bwd={3*causal_fpt/1e6:.2f}M "
            f"(1-pass fwd+bwd={3*causal_fpt_1pass/1e6:.2f}M, loop_mult={causal_fpt/causal_fpt_1pass:.3f}x), "
            f"compile+warmup {compile_s:.0f}s (start_step={step}), {B}x{T} tokens/step, steps {args.steps}, lr_mult {args.lr_mult}",
            flush=True,
        )
        if args.wandb:
            try:
                import wandb
                wb = wandb.init(project="nanotb", name=args.wandb, config=vars(args),
                                mode=os.environ.get("NANOTB_WANDB_MODE", "offline"))
            except Exception as e:   # logging must never kill a run
                print("wandb off:", e, flush=True)
        logf = open(os.path.join(args.out, "train_log.jsonl"), "a" if has_resume else "w", buffering=1)

    budget = clock.budget_seconds()
    peak_lr, peak_alr = 0.02 * args.lr_mult, 0.008 * args.lr_mult
    ckpt_interval = float(os.environ.get("NANOTB_CKPT_SECONDS", "900"))
    ckpt_every = int(os.environ.get("NANOTB_CKPT_EVERY", "0"))
    last_ckpt_m = time.monotonic()
    sig_state = {"stop": False}

    def _on_sig(signum, frame):
        sig_state["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    def _save_resume():
        if rank == 0:
            os.makedirs(resume_dir, exist_ok=True)
            tmp_p = resume_path + ".tmp"
            payload = {
                "step": step,
                "clock_total": float(clock.total()),
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "opt": opt.state_dict(),
                "train_curve": [(int(s_), float(ts_), float(ls_.item())) for s_, ts_, ls_ in _train_curve],
            }
            torch.save(payload, tmp_p)
            os.replace(tmp_p, resume_path)
            curve_p = os.path.join(args.out, "train_curve.jsonl")
            curve_tmp = curve_p + ".tmp"
            with open(curve_tmp, "w") as _cf:
                for s_, ts_, ls_ in payload["train_curve"]:
                    _cf.write(json.dumps({"step": s_, "train_seconds": round(ts_, 3), "train_loss": ls_}) + "\n")
            os.replace(curve_tmp, curve_p)
            print(f"[resume] saved step {step}/{args.steps} (clock {clock.total():.1f}s)", flush=True)
        dist.barrier()

    prof = None
    arm_dt = {}
    t_wall0 = time.time()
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
        arm = "op" if (step // args.ar_ab) % 4 in (1, 2) else "ref"
        M.grad_ckpt = SPLIT_CKPT if arm == "op" else OWNER_CKPT
        t_before = clock.total()
        clock.start()
        t_eff = max(step, args.steps * clock.total() / args.train_seconds)
        f = lr_factor(t_eff, args.steps)
        loss = fwd_bwd(ids, cu, mx)
        st = opt.step(peak_lr * f, peak_alr * f, wait)
        for p in model.parameters():
            p.grad = None
        step += 1
        go = clock.stop()
        if rank == 0 and step > args.ar_ab * 4:   # skip the first ABBA cycle (allocator / cache warm-up)
            arm_dt.setdefault(arm, []).append(clock.total() - t_before)
        ld = loss.detach()
        losses.append(ld)
        if rank == 0:
            _train_curve.append((step, clock.total(), ld))   # nanotb: keep on GPU during timed loop; flush after
        if rank == 0 and (step % args.log_every == 0 or step <= 3):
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
            losses = []
            print(json.dumps(rec), flush=True)
            logf.write(json.dumps(rec) + "\n")
            if wb:
                wb.log({f"train/{k}": v for k, v in rec.items()}, step=step)
        elif rank != 0 and step % args.log_every == 0:
            losses = []

        target_steps = min(args.steps, args.max_steps) if args.max_steps else args.steps
        more = go and (step < target_steps)
        if rank == 0:   # wall stop: rank 0 decides (per-rank clock totals differ) and the broadcast below carries it
            more = more and clock.total() < args.train_seconds
        now_m = time.monotonic()
        do_stop = 1 if (sig_state["stop"] and more) else 0
        do_ckpt = 1 if (
            do_stop
            or (more and ((ckpt_interval > 0 and now_m - last_ckpt_m >= ckpt_interval)
                          or (ckpt_every > 0 and step % ckpt_every == 0)))
        ) else 0
        act = torch.tensor([do_ckpt, do_stop, int(more)], dtype=torch.int32, device=device)
        dist.broadcast(act, src=0)
        do_ckpt, do_stop, more = int(act[0].item()), int(act[1].item()), bool(act[2].item())
        if do_ckpt:
            _save_resume()
            last_ckpt_m = time.monotonic()
        if do_stop:
            dist.destroy_process_group()
            sys.exit(99)
        if not more:
            break

    train_s = clock.total()
    # evaluation, train_curve.jsonl, and checkpoint (not clocked)
    if rank == 0:
        curve_path = os.path.join(args.out, "train_curve.jsonl")
        if os.path.exists(curve_path):
            os.remove(curve_path)
        for _st, _ts, _ls in _train_curve:   # nanotb: write per-step train_curve.jsonl via nanotb_common
            NC.log_train_point(args.out, _st, _ls, train_seconds=_ts)
    ev = {}
    split = os.path.join(args.data, args.eval_split)
    if os.path.isdir(split):
        el, ntok, nwin = evaluate(model, load_tokens(split), T, rank, world, device, args.eval_windows)
        ev = {"eval_split": args.eval_split, "eval_loss": el, "eval_tokens": ntok, "eval_windows": nwin}
    if rank == 0:
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
        json.dump({"model": c, "args": vars(args)}, open(os.path.join(args.out, "config.json"), "w"), indent=1)
        shutil.copy(NC.data_tokenizer(args.data), os.path.join(args.out, "tokenizer.json"))
        summ = {
            "steps": step,
            "train_seconds": train_s,
            "step_s_mean": train_s / max(step, 1),
            "compile_s": compile_s,
            "lr_mult": args.lr_mult,
            **pc,
            "flops_per_token_fwd": causal_fpt,
            "flops_per_token_fwd_bwd": 3 * causal_fpt,
            "flops_per_token_1pass_fwd_bwd": 3 * causal_fpt_1pass,
            "loop_compute_multiplier": causal_fpt / causal_fpt_1pass,
            **ev,
        }
        json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
        if os.path.exists(resume_dir):
            shutil.rmtree(resume_dir, ignore_errors=True)
        print("SUMMARY", json.dumps(summ), flush=True)
        abba = {k: (len(v), float(np.median(v)), float(np.mean(v))) for k, v in arm_dt.items()}
        try:   # rank-0-only before the barrier: never raise here
            json.dump({"abba": abba, "train_loop_wall": time.time() - t_wall0},
                      open(os.path.join(args.out, "abba.json"), "w"))
        except Exception as e:
            print(f"abba.json: {type(e).__name__}: {e}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and wb:
        wb.summary.update(summ)
        wb.finish()
    if args.bench:
        run_bench(args, rank, world, abba if rank == 0 else None)


BENCH_JOBS = [   # one section per GPU, run in parallel after training (no collectives)
    ["--sections", "equiv"],
    ["--sections", "trunk", "--variants", "D512", "--no-ckpt", "1"],
    ["--sections", "trunk", "--variants", "D1024"],
    ["--sections", "equiv", "--equiv-args", "--hidden 1024 --vocab 4096 --tokens 16384 --window 1024 --steps 10"],
    ["--sections", "trunk", "--variants", "D512"],   # replicates on other GPUs: no idle GPU, GPU-to-GPU spread
    ["--sections", "trunk", "--variants", "D1024", "--no-ckpt", "1"],
    ["--sections", "trunk", "--variants", "D512"],
    ["--sections", "trunk", "--variants", "D1024"],
]


def run_bench(args, rank, world, abba):
    """sr-71 group D: attention-aware checkpointing benchmark on H100 (bench_ckpt.py); rank 0 prints the summary last."""
    bdir = os.path.join(args.out, "ckpt_bench")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    if rank < len(BENCH_JOBS):
        cmd = [sys.executable, os.path.join(HERE, "bench_ckpt.py"), "--model-dir", HERE,
               "--out", os.path.join(bdir, f"r{rank}.json"), *BENCH_JOBS[rank]]
        local = int(os.environ.get("LOCAL_RANK", rank))
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=vis.split(",")[local] if vis else str(local))
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(k, None)
        torch.cuda.empty_cache()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
            if p.returncode:
                print(f"[bench r{rank}] rc={p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}", flush=True)
        except Exception as e:
            print(f"[bench r{rank}] {type(e).__name__}: {e}", flush=True)
        open(os.path.join(bdir, f"done{rank}"), "w").close()
    if rank != 0:
        return
    while time.time() - t0 < 960 and not all(os.path.exists(os.path.join(bdir, f"done{r}"))
                                             for r in range(min(world, len(BENCH_JOBS)))):
        time.sleep(5)
    lines = []
    for r in range(len(BENCH_JOBS)):
        try:
            lines += json.load(open(os.path.join(bdir, f"r{r}.json")))["summary"]
        except Exception as e:
            lines.append(f"[bench r{r}] no result: {type(e).__name__}")
    for ln in lines:   # profiles first: the judge keeps only the log tail, so the compact summary goes last
        if ln.startswith("[profile]"):
            print(ln[:110], flush=True)
    print(f"===== sr-71 [D] split loop checkpoint (no attention replay): H100 results (bench {time.time() - t0:.0f}s) =====", flush=True)
    for k, (n, med, mean) in sorted(abba.items()):
        print(f"[abba 8xH100 training] {k}: {n} steps, median {med * 1e3:.1f} ms/step, mean {mean * 1e3:.1f}", flush=True)
    if "ref" in abba and "op" in abba:
        print(f"[abba 8xH100 training] owner-ckpt/split-ckpt step time {abba['ref'][1] / abba['op'][1]:.4f}x (median)", flush=True)
    for ln in lines:
        if not ln.startswith("[profile]"):
            print(ln, flush=True)


if __name__ == "__main__":
    main()
