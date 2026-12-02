"""Inkling 2 Mini (dense variant) + MuonH + Group D 8-module stack on nanotb (`sr-56/d-inkling-msggate-dynsconv-h100`).

    torchrun --standalone --nproc_per_node=8 train.py --data <dir> --out <dir> --seed <int>

Cycles cleanly across the 4 factorial arms on top of the 6-module Group D trunk (`inkling_attnres` + `inkling_ckpt` +
`inkling_attn_fused` + `inkling_static_sconv` + `inkling_inplace_ce` + `inkling_sconv`):
  - d6_base    : `sr71::dyn_sconv` + owner compiled `MessageGate`
  - d6_dynsconv: `sr56::dyn_sconv` (`inkling_dyn_sconv`) + owner compiled `MessageGate`
  - d6_msggate : `sr71::dyn_sconv` + `sr56` fused Triton `MessageGate` + QKV `RMSNorm` (`inkling_msg_gate`)
  - d6_both    : `sr56::dyn_sconv` + `sr56` fused Triton `MessageGate` (`d8` complete Group D stack)
in counterbalanced 8-block `A B C D D C B A` order with pre-bound compiled stage functions (zero Dynamo re-guards),
writes the scored checkpoint (`model.pt`, `config.json`, `tokenizer.json`, `train_curve.jsonl`), frees training HBM,
destroys the process group, and dispatches `bench_h100.py` across all 8 H100 GPUs in parallel.
"""
import argparse
import datetime
import gc
import json
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types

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
import inkling_attnres  # noqa: E402
import inkling_sconv  # noqa: E402
import inkling_ckpt  # noqa: E402
import inkling_attn_fused  # noqa: E402
import inkling_static_sconv  # noqa: E402
import inkling_inplace_ce  # noqa: E402
import inkling_dyn_sconv  # noqa: E402
import inkling_msg_gate  # noqa: E402

STOCK_BLOCK_FWD = M.Block.forward
STOCK_CKPT_PRE = inkling_ckpt._pre
STOCK_MSG_GATE_FN = M._msg_gate_fn

inkling_ckpt.patch(M)
inkling_msg_gate.patch(M)
inkling_msg_gate.patch_ckpt(inkling_ckpt)
SR56_BLOCK_FWD = M.Block.forward
SR56_CKPT_PRE = inkling_ckpt._pre

# Restore stock message-gate hooks until an arm activates
M.Block.forward = STOCK_BLOCK_FWD
inkling_ckpt._pre = STOCK_CKPT_PRE
M._MSG_GATE = STOCK_MSG_GATE_FN


def _bind_fn(fn, globs, suffix):
    return types.FunctionType(fn.__code__, globs, f"{fn.__name__}_{suffix}", fn.__defaults__, fn.__closure__)


def build_compiled_arms(do_compile: bool):
    """Build pre-compiled static stages (`sr54::static_sconv`), `_FULL_PRE` pair (`sr71` vs `sr56`), and `_MSG_GATE`."""
    g_static = dict(M.__dict__, static_sconv=inkling_static_sconv.static_sconv)
    slide_pre = _bind_fn(M._sliding_attn_pre, g_static, "sr54")
    attn_post = _bind_fn(M._attn_out_and_sconv, g_static, "sr54")
    mlp_post = _bind_fn(M._mlp_and_sconv, g_static, "sr54")

    g_dyn_sr71 = dict(M.__dict__, dynamic_sconv=inkling_sconv.dynamic_sconv)
    g_dyn_sr56 = dict(M.__dict__, dynamic_sconv=inkling_dyn_sconv.dynamic_sconv)
    full_pre_sr71 = _bind_fn(M._full_attn_pre, g_dyn_sr71, "sr71")
    full_pre_sr56 = _bind_fn(M._full_attn_pre, g_dyn_sr56, "sr56")

    if do_compile:
        M._SLIDE_PRE = torch.compile(slide_pre)
        M._ATTN_POST = torch.compile(attn_post)
        M._MLP_POST = torch.compile(mlp_post)
        fp71 = torch.compile(full_pre_sr71)
        fp56 = torch.compile(full_pre_sr56)
        mg_ref = torch.compile(STOCK_MSG_GATE_FN)
    else:
        M._SLIDE_PRE = slide_pre
        M._ATTN_POST = attn_post
        M._MLP_POST = mlp_post
        fp71 = full_pre_sr71
        fp56 = full_pre_sr56
        mg_ref = STOCK_MSG_GATE_FN

    mg_pack_ref = (mg_ref, STOCK_BLOCK_FWD, STOCK_CKPT_PRE)
    mg_pack_sr56 = (inkling_msg_gate.msg_gate_fused, SR56_BLOCK_FWD, SR56_CKPT_PRE)
    return {
        "d6_base":     (fp71, mg_pack_ref),
        "d6_dynsconv": (fp56, mg_pack_ref),
        "d6_msggate":  (fp71, mg_pack_sr56),
        "d6_both":     (fp56, mg_pack_sr56),
    }


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.5")))
    ap.add_argument("--steps", type=int, default=4959)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--eval_split", default="none")   # speedrun: never read dev split
    ap.add_argument("--eval_windows", type=int, default=0)
    ap.add_argument("--time_schedule", type=int, default=int(os.environ.get("NANOTB_TIME_SCHEDULE", "0")))
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=32)
    ap.add_argument("--sparse_embed_reduce", type=int, default=1)
    ap.add_argument("--profile", type=int, default=0)
    ap.add_argument("--wandb", default="")
    ap.add_argument("--train_seconds", type=float, default=float(os.environ.get("TRAIN_SECONDS", "320")))
    ap.add_argument("--ar_ab", type=int, default=2)
    ap.add_argument("--bench", type=int, default=1)
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------------------- data
def resolve_train_dir(data_arg: str) -> str:
    if os.path.isfile(os.path.join(data_arg, "tokens.bin")):
        return data_arg
    return os.path.join(data_arg, "train")


def resolve_tokenizer_path(data_arg: str) -> str:
    for cand_root in (data_arg, os.path.dirname(os.path.abspath(data_arg))):
        cand = os.path.join(cand_root, "tokenizer", "tokenizer.json")
        if os.path.isfile(cand):
            return cand
    return NC.data_tokenizer(data_arg)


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


def flops_per_token(c, T, num_passes=None):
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
    return backbone_dense + n_full * attn_full_lev + n_slide * attn_slide_lev + head, \
           backbone_dense + n_full * attn_full_causal + n_slide * attn_slide_causal + head


def _spawn_gpu_busy_probe():
    """Asynchronous one-shot nvidia-smi probe on rank 0 confirming all 8 GPUs are active."""
    def _probe():
        try:
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5,
            )
            if r.returncode == 0 and r.stdout.strip():
                compact = " | ".join(ln.strip() for ln in r.stdout.strip().splitlines())
                print(f"[gpu-busy] {compact}", flush=True)
        except Exception as e:
            print(f"[gpu-busy] probe skipped: {type(e).__name__}: {e}", flush=True)

    threading.Thread(target=_probe, daemon=True).start()


CYCLE = (
    "d6_base", "d6_dynsconv", "d6_msggate", "d6_both",
    "d6_both", "d6_msggate", "d6_dynsconv", "d6_base",
)


def train_main():
    args = parse()
    use_cuda = torch.cuda.is_available()
    local = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        dist.init_process_group("nccl", device_id=device, timeout=datetime.timedelta(seconds=300))
        torch.backends.cuda.matmul.allow_tf32 = True
        M._BLOCK_AR = inkling_attnres.block_attn_res
        M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused
    else:
        device = torch.device("cpu")
        dist.init_process_group("gloo", timeout=datetime.timedelta(seconds=300))
    rank, world = dist.get_rank(), dist.get_world_size()
    T, B = args.seq_len, args.batch
    assert B % world == 0
    bl = B // world
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    clock.init(args.out)

    model = M.Inkling2Mini(dict(M.CONFIG, seq_len=T)).to(device)
    model.init_weights(args.seed)
    opt = MuonH(model)
    c = model.c
    pc = model.param_counts()
    n_params = pc["total_params"]

    global _ce_chunk_c, _adamh_c
    do_compile = bool(args.compile and use_cuda)
    arm_cfgs = build_compiled_arms(do_compile)
    if do_compile:
        _ce_chunk_c = torch.compile(_ce_chunk)
        _adamh_c = torch.compile(_adamh)

    def activate_arm(name: str):
        fp_fn, (mg_fn, blk_fwd, ckpt_pre) = arm_cfgs[name]
        M._FULL_PRE = fp_fn
        M._MSG_GATE = mg_fn
        M.Block.forward = blk_fwd
        inkling_ckpt._pre = ckpt_pre

    train_dir = resolve_train_dir(args.data)
    train_toks = load_tokens(train_dir)
    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed, pin=use_cuda)
    gW = torch.zeros_like(model.lm_head.weight)
    group_of = {}
    for p in opt.muon:
        group_of[p] = "muon"
    for p in opt.adam_params:
        group_of[p] = "adam"
    works = {"muon": [], "head": [], "adam": []}
    to_div = {"muon": [], "head": [], "adam": []}
    reduce_op = dist.ReduceOp.AVG if use_cuda else dist.ReduceOp.SUM

    emb = model.embed.weight
    emb_rows = {}

    def _reduce_hook(p):
        if p is emb and args.sparse_embed_reduce:
            idx = loader.uniq
            rows = p.grad.index_select(0, idx)
            emb_rows["v"] = (idx, rows)
            works["adam"].append(dist.all_reduce(rows, op=reduce_op, async_op=True))
            if not use_cuda:
                to_div["adam"].append(rows)
            return
        works[group_of[p]].append(dist.all_reduce(p.grad, op=reduce_op, async_op=True))
        if not use_cuda:
            to_div[group_of[p]].append(p.grad)

    for p in group_of:
        p.register_post_accumulate_grad_hook(_reduce_hook)

    def wait(group):
        for wk in works[group]:
            wk.wait()
        works[group] = []
        if not use_cuda:
            for t_ in to_div[group]:
                t_.div_(world)
            to_div[group] = []
        if group == "adam" and emb_rows:
            idx, rows = emb_rows.pop("v")
            emb.grad.index_copy_(0, idx, rows)

    w_mask = torch.ones(bl, T, device=device)
    w_mask[:, -1] = 0
    w_mask = w_mask.flatten()
    ce_cls = inkling_inplace_ce.InplaceChunkedCE

    def fwd_bwd(ids, cu):
        h = model.hidden(ids, cu, T)
        tgt = torch.roll(ids, -1)
        loss = ce_cls.apply(h, model.lm_head.weight, tgt, w_mask, args.ce_chunk, gW)
        works["head"].append(dist.all_reduce(gW, op=reduce_op, async_op=True))
        if not use_cuda:
            to_div["head"].append(gW)
        loss.backward()
        model.lm_head.weight.grad = gW
        return loss

    # Warm-up (compilation of all 4 factorial arms): 4 steps, then restore exact initial weights & optimizer (unclocked)
    # Keep init_model on CPU so 4-arm compilation never holds a duplicate GPU weight copy (RECENT_FAILURES N1).
    t_c = time.time()
    init_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for arm_name in ("d6_base", "d6_dynsconv", "d6_msggate", "d6_both"):
        activate_arm(arm_name)
        ids, cu, _ = loader.next(device)
        fwd_bwd(ids, cu)
        opt.step(0.0, 0.0, wait)
        for p in model.parameters():
            p.grad = None
    if use_cuda:
        torch.cuda.synchronize()
    loader.close()
    model.load_state_dict({k: v.to(device=device) for k, v in init_model.items()})
    del init_model
    opt.buf = [b.zero_() for b in opt.buf]
    opt.h_mu.zero_(), opt.h_nu.zero_()
    opt.t = 0
    opt.adam = torch.optim.Adam(opt.adam_params, lr=0.0, betas=(opt.b1, opt.b2), eps=opt.eps, weight_decay=0.0,
                                fused=use_cuda)
    for p in model.parameters():
        p.grad = None
    compile_s = time.time() - t_c

    step, losses, _train_curve = 0, [], []
    last_t = 0.0
    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed, start_step=step, pin=use_cuda)

    lev_fpt, causal_fpt = flops_per_token(c, T)
    _, causal_fpt_1pass = flops_per_token(c, T, num_passes=1)
    peak = 989e12
    logf = None
    if rank == 0:
        print(
            f"params total={n_params} ({n_params/1e6:.2f}M) non_embed={pc['non_embed_params']} "
            f"({pc['non_embed_params']/1e6:.2f}M) logical_non_embed={pc['logical_non_embed_activations']} "
            f"({pc['logical_non_embed_activations']/1e6:.2f}M) compile+warmup {compile_s:.1f}s, "
            f"{B}x{T} tokens/step, train_seconds={args.train_seconds}, ar_ab={args.ar_ab}",
            flush=True,
        )
        logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1)

    peak_lr, peak_alr = 0.02 * args.lr_mult, 0.008 * args.lr_mult
    sig_state = {"stop": False}

    def _on_sig(signum, frame):
        sig_state["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    arm_dt = {}
    t_wall0 = time.time()
    warmup_skip = args.ar_ab * len(CYCLE) if not args.max_steps else 0
    while True:
        ids, cu, _ = loader.next(device)
        arm = CYCLE[(step // max(1, args.ar_ab)) % len(CYCLE)]
        activate_arm(arm)
        if rank == 0 and use_cuda and step == 1:
            _spawn_gpu_busy_probe()
        t_before = clock.total()
        clock.start()
        t_eff = max(step, args.steps * clock.total() / max(args.train_seconds, 1e-3))
        f = lr_factor(t_eff, args.steps)
        loss = fwd_bwd(ids, cu)
        st = opt.step(peak_lr * f, peak_alr * f, wait)
        for p in model.parameters():
            p.grad = None
        if use_cuda:
            torch.cuda.synchronize()
        step += 1
        go = clock.stop()
        ld = loss.detach()
        losses.append(ld)

        target_steps = min(args.steps, args.max_steps) if args.max_steps else args.steps
        more = bool(go and (step < target_steps) and not sig_state["stop"])
        if rank == 0:
            try:
                if step > warmup_skip:
                    arm_dt.setdefault(arm, []).append(clock.total() - t_before)
                _train_curve.append((step, clock.total(), ld))
                if step % args.log_every == 0 or step <= 4:
                    ls = torch.stack(losses).float()
                    dist_t = clock.total() - last_t
                    n_steps = len(losses)
                    last_t = clock.total()
                    dt = dist_t / max(n_steps, 1)
                    rec = {
                        "step": step, "arm": arm, "loss": ls.mean().item(), "lr_factor": f, "step_s": dt,
                        "clock_s": clock.total(), "tok_s": B * T / max(dt, 1e-9),
                        "mfu_levanter": lev_fpt * 3 * B * T / max(dt, 1e-9) / (world * peak),
                        "mfu_causal": causal_fpt * 3 * B * T / max(dt, 1e-9) / (world * peak),
                        **{k: v.item() for k, v in st.items()},
                    }
                    losses = []
                    print(json.dumps(rec), flush=True)
                    logf.write(json.dumps(rec) + "\n")
                more = bool(more and (clock.total() < args.train_seconds))
            except Exception:
                print(f"[rank0-guard] step {step} logging error:\n{traceback.format_exc()}", flush=True)
                more = False
        elif step % args.log_every == 0:
            losses = []

        act = torch.tensor([int(more)], dtype=torch.int32, device=device)
        dist.broadcast(act, src=0)
        if not bool(act[0].item()):
            break

    loader.close()
    train_s = clock.total()
    abba = None
    save_ok = 1
    if rank == 0:
        try:
            if logf is not None:
                logf.close()
            curve_path = os.path.join(args.out, "train_curve.jsonl")
            if os.path.exists(curve_path):
                os.remove(curve_path)
            for _st, _ts, _ls in _train_curve:
                NC.log_train_point(args.out, _st, _ls, train_seconds=_ts)
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.path.join(args.out, "model.pt"))
            json.dump({"model": c, "args": vars(args)}, open(os.path.join(args.out, "config.json"), "w"), indent=1)
            tok_src = resolve_tokenizer_path(args.data)
            shutil.copy(tok_src, os.path.join(args.out, "tokenizer.json"))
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
            }
            json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
            print("SUMMARY", json.dumps(summ), flush=True)
            abba = {k: (len(v), float(np.median(v)), float(np.mean(v))) for k, v in arm_dt.items()}
            json.dump({"abba": abba, "train_loop_wall": time.time() - t_wall0},
                      open(os.path.join(args.out, "abba.json"), "w"), indent=1)
        except Exception:
            save_ok = 0
            print(f"[rank0-guard] checkpoint save error:\n{traceback.format_exc()}", flush=True)

    save_flag = torch.tensor([save_ok], dtype=torch.int32, device=device)
    dist.broadcast(save_flag, src=0)
    dist.barrier()
    dist.destroy_process_group()
    del model, opt, gW, w_mask, _train_curve, losses
    if int(save_flag[0].item()) != 1:
        raise RuntimeError("rank 0 checkpoint save failed")
    return args, rank, world, abba


BENCH_JOBS = [
    ["--section", "equiv_dynsconv"],
    ["--section", "equiv_msggate"],
    ["--section", "iso_dynsconv"],
    ["--section", "iso_msggate"],
    ["--section", "e2e_d512_d4"],
    ["--section", "e2e_d512_d6"],
    ["--section", "e2e_d1024_v32k_d4"],
    ["--section", "e2e_d1024_v32k_d6"],
]


def run_bench(args, rank, world, abba):
    """Run per-GPU SM90 verification & factorial ABBA in parallel across all 8 GPUs; rank 0 prints summary last."""
    bdir = os.path.join(args.out, "sr56_bench")
    os.makedirs(bdir, exist_ok=True)
    t0 = time.time()
    n_jobs = len(BENCH_JOBS)
    # If world < n_jobs (e.g. local 2-rank smoke with BENCH_DRY=1), stripe jobs across ranks so every section is smoked.
    my_jobs = [j for j in range(n_jobs) if j % world == rank] if os.environ.get("BENCH_DRY") == "1" else (
        [rank] if rank < n_jobs else []
    )
    local = int(os.environ.get("LOCAL_RANK", rank))
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    gpu_str = vis.split(",")[local] if vis else str(local)
    for j in my_jobs:
        cmd = [sys.executable, os.path.join(HERE, "bench_h100.py"),
               "--out", os.path.join(bdir, f"r{j}.json"), *BENCH_JOBS[j]]
        env = dict(os.environ)
        if torch.cuda.is_available():
            env["CUDA_VISIBLE_DEVICES"] = gpu_str
        for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
            env.pop(k, None)
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=900, env=env)
            if p.returncode:
                print(f"[bench r{j}] rc={p.returncode}\n{p.stdout[-2000:]}\n{p.stderr[-3000:]}", flush=True)
        except Exception as e:
            print(f"[bench r{j}] {type(e).__name__}: {e}", flush=True)
        open(os.path.join(bdir, f"done{j}"), "w").close()

    if rank != 0:
        return
    expected = n_jobs if os.environ.get("BENCH_DRY") == "1" else min(world, n_jobs)
    while time.time() - t0 < 960 and not all(os.path.exists(os.path.join(bdir, f"done{r}")) for r in range(expected)):
        time.sleep(2 if os.environ.get("BENCH_DRY") == "1" else 5)

    lines = []
    for r in range(expected):
        try:
            lines += json.load(open(os.path.join(bdir, f"r{r}.json")))["summary"]
        except Exception as e:
            lines.append(f"[bench r{r}] no result: {type(e).__name__}: {e}")

    # Print [profile] lines first so the bounded judge train_log_tail keeps the compact numerical summary intact.
    for ln in lines:
        if ln.startswith("[profile]"):
            print(ln[:118], flush=True)

    print(f"===== sr-56 [D] SM90 dyn_sconv + MessageGate on Inkling 2 Mini (bench {time.time() - t0:.0f}s) =====",
          flush=True)
    if abba:
        base_med = abba.get("d6_base", (0, 0.0, 0.0))[1]
        for k in ("d6_base", "d6_dynsconv", "d6_msggate", "d6_both"):
            if k in abba:
                n, med, mean = abba[k]
                sp = (base_med / med) if (base_med > 0 and med > 0) else 1.0
                delta_ms = (med - base_med) * 1e3 if base_med > 0 else 0.0
                print(f"[abba 8xH100 DDP D512 V128k] {k:11s}: {n:2d} steps, median {med*1e3:7.1f} ms/step "
                      f"(mean {mean*1e3:7.1f} ms, {delta_ms:+6.1f} ms, {sp:.4f}x vs d6_base)", flush=True)
    for ln in lines:
        if not ln.startswith("[profile]"):
            print(ln, flush=True)


def main():
    args, rank, world, abba = train_main()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if args.bench:
        run_bench(args, rank, world, abba)


if __name__ == "__main__":
    main()
