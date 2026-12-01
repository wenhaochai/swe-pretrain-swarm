"""Qwen3 130M + MuonH trainer for the nanotb iso-parameter architecture comparison, copied from baselines/qwen3_130m/train.py
with the protocol adjustments (ARCH_PROTOCOL.md, RULE_32K.md):

    torchrun --standalone --nproc_per_node=8 train.py --data <dir> --out <dir> --seed <int>

Recipe:
  data       32768-token windows cut from the concatenated train stream (BOS + ids + EOS per session); one linear
             permutation of the windows (Levanter permutation_type="linear"), read again in the same order once
             exhausted (Levanter's mixture restart strategy); 16 windows per step (2 per GPU). Attention is causal
             within a document (new document after each EOS); loss on every position but the last of each window.
  optimizer  MuonH on the block matrices (Newton-Schulz 5 steps, "simple" coefficients, momentum 0.95 Nesterov, eps
             1e-5; update scaled to the parameter's Frobenius norm, norm kept fixed), AdamH on lm_head (Adam direction,
             same norm-preserving step, lr = the Muon lr), Adam on the embedding and the norm weights (beta 0.9/0.98,
             eps 1e-20, no weight decay). Gradients clipped to global norm 1 within each of the three groups.
  schedule   peak lr 0.02 (MuonH, AdamH) and 0.008 (Adam) x lr_mult; constant for the first 20% of the steps, then
             linear to 0 (Levanter linear, decay 0.8, warmup 0, min_lr_ratio 0). 4959 steps, step-based schedule
             (--time_schedule 0 by default per ARCH_PROTOCOL.md).
  precision  f32 master weights and optimizer state, bf16 compute, f32 softmax cross-entropy.
"""
import argparse
import json
import math
import os
import shutil
import sys
import threading
import queue
import time

import numpy as np
import torch
import torch.distributed as dist

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), os.path.dirname(os.path.dirname(os.path.dirname(HERE)))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)
from nanotb import clock  # noqa: E402

import model as M  # noqa: E402
import nanotb_common as NC  # noqa: E402  # nanotb: tokenizer lookup + per-step train_curve.jsonl


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", 0.5)))  # nanotb: optional sweep env
    ap.add_argument("--steps", type=int, default=4959)
    ap.add_argument("--batch", type=int, default=16)        # windows per step (global)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--eval_split", default="dev")
    ap.add_argument("--eval_windows", type=int, default=0)  # 0 = all
    ap.add_argument("--time_schedule", type=int, default=0)  # nanotb: step-based schedule per ARCH_PROTOCOL.md
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", 0)))  # nanotb: optional smoke env
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--sparse_embed_reduce", type=int, default=1)   # all-reduce only the embedding rows in the batch
    ap.add_argument("--profile", type=int, default=0)       # >0: profile 3 steps from this step on, print, exit
    ap.add_argument("--wandb", default="")                  # run name; empty = off
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------------------- data
def load_tokens(split_dir):
    toks = np.memmap(os.path.join(split_dir, "tokens.bin"), dtype=np.uint32, mode="r")
    off = np.load(os.path.join(split_dir, "offsets.npy"))
    k = min(len(off), 64)
    assert (toks[off[:k, 0]] == M.BOS_ID).all() and (toks[off[:k, 1] - 1] == M.EOS_ID).all(), "expected BOS..EOS sessions"
    if os.environ.get("SR69_SUBSET") == "1":   # sr-69: concatenate only the sessions in offsets.npy (a subset of rows)
        toks = np.concatenate([np.asarray(toks[a:b]) for a, b in off])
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
        self.adam_params = [model.embed.weight] + [p for p in model.parameters() if p.ndim == 1]
        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == n_all
        self.adam = torch.optim.Adam(self.adam_params, lr=0.0, betas=(beta1, beta2), eps=eps, weight_decay=0.0,
                                     fused=True)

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
        # Adam on embedding + norms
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
def evaluate(model, toks, T, rank, world, device, rope, max_windows=0, bl=2):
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
        cos, sin = rope[0].repeat(b, 1), rope[1].repeat(b, 1)
        h = model.hidden(ids, cos, sin, cu, mx)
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
def flops_per_token(c, T):
    """levanter.utils.flop_utils.lm_flops_per_token (forward; attention counted over the full T x T map) and the
    causal count (half the attention map)."""
    D, I, L, H, V = c["hidden"], c["inter"], c["layers"], c["heads"], c["vocab"]
    hd = c["head_dim"]
    mlp = 2 * 3 * D * I
    qkv = 2 * D * (H * hd + 2 * c["kv_heads"] * hd)
    attn_full = (2 * T * T * H * hd + 3 * T * T * H + 2 * T * T * hd * H) / T
    dense = 2 * (H * hd) * D
    lev = L * (mlp + dense) + L * (qkv + attn_full) + 2 * D * V
    causal = L * (mlp + dense + qkv) + L * (4 * (T / 2) * (H * hd)) + 2 * D * V
    return lev, causal


def _sr69_agree_steps(args, step_s, rank):
    """sr-69: write this arm's step time, wait for the other arms, set args.steps = min over arms of budget / step_s."""
    cal_dir, n_arms = os.environ["SR69_CAL_DIR"], int(os.environ["SR69_CAL_ARMS"])
    budget = float(os.environ["NANOTB_TRAIN_SECONDS"])
    name = os.environ.get("SR69_ARM", str(os.getpid()))
    os.makedirs(cal_dir, exist_ok=True)
    if rank == 0:
        with open(os.path.join(cal_dir, name + ".tmp"), "w") as f:
            json.dump({"arm": name, "step_s": step_s, "max_steps": int(budget / step_s)}, f)
        os.replace(os.path.join(cal_dir, name + ".tmp"), os.path.join(cal_dir, name + ".json"))
    t0 = time.time()
    while True:
        fs = [f for f in os.listdir(cal_dir) if f.endswith(".json")]
        if len(fs) >= n_arms or time.time() - t0 > float(os.environ.get("SR69_CAL_WAIT", "1800")):
            break
        time.sleep(2.0)
    cal = [json.load(open(os.path.join(cal_dir, f))) for f in fs]
    args.steps = max(1, int(0.97 * min(c["max_steps"] for c in cal)))
    print(f"[sr69] step_s={step_s:.4f} arms={len(cal)} agreed steps={args.steps} "
          f"({json.dumps({c['arm']: round(c['step_s'], 4) for c in cal})})", flush=True)


def main():
    args = parse()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    local = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    torch.backends.cuda.matmul.allow_tf32 = True   # f32 matmuls are only the Newton-Schulz iterations
    clock.init(args.out)
    T, B = args.seq_len, args.batch
    assert B % world == 0
    bl = B // world
    if rank == 0:
        os.makedirs(args.out, exist_ok=True)

    model = M.Qwen3(dict(M.CONFIG, **json.loads(os.environ.get("SR69_CFG", "{}")), seq_len=T)).to(device)
    model.init_weights(args.seed)
    opt = MuonH(model)
    c = model.c
    pcounts = M.param_counts(model)
    n_params = pcounts["total_params"]
    rope = M.rope_tables(T, c["head_dim"], c["rope_theta"], device)
    cos, sin = rope[0].repeat(bl, 1), rope[1].repeat(bl, 1)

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
        h = model.hidden(ids, cos, sin, cu, T)   # max_seqlen: the window length (an upper bound)
        tgt = torch.roll(ids, -1)   # the last position of each window is masked, so the roll's wrap is unused
        loss = ChunkedCE.apply(h, model.lm_head.weight, tgt, w_mask, args.ce_chunk, gW)
        works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
        loss.backward()
        model.lm_head.weight.grad = gW
        return loss

    # warm-up (compilation): two steps, then restore the initial weights and optimizer state (not clocked)
    t_c = time.time()
    init_model = {k: v.clone() for k, v in model.state_dict().items()}
    n_cal = int(os.environ.get("SR69_CAL_STEPS", "0"))   # sr-69: extra lr-0 steps, timed (weights are restored below)
    for i_w in range(2 + n_cal):
        if i_w == 2 + n_cal // 4:
            torch.cuda.synchronize()
            t_cal, n_timed = time.time(), 2 + n_cal - i_w
        ids, cu, mx = loader.next(device)
        fwd_bwd(ids, cu, mx)
        opt.step(0.0, 0.0, wait)
    torch.cuda.synchronize()
    if n_cal:
        _sr69_agree_steps(args, (time.time() - t_cal) / n_timed, rank)
    model.load_state_dict(init_model)
    opt.buf = [b.zero_() for b in opt.buf]
    opt.h_mu.zero_(), opt.h_nu.zero_()
    opt.t = 0
    opt.adam = torch.optim.Adam(opt.adam_params, lr=0.0, betas=(opt.b1, opt.b2), eps=opt.eps, weight_decay=0.0,
                                fused=True)
    for p in model.parameters():
        p.grad = None
    del init_model
    loader = Loader(train_toks, T, B, rank, world, data_seed=42 + args.seed)   # restart the data order
    compile_s = time.time() - t_c

    lev_fpt, causal_fpt = flops_per_token(c, T)
    peak = 989e12
    wb = None
    if rank == 0:
        print(
            f"params total={n_params} ({n_params/1e6:.2f}M) embed={pcounts['embed_params']} "
            f"lm_head={pcounts['lm_head_params']} non_embed={pcounts['non_embedding_params']} "
            f"active_non_embed={pcounts['active_non_embedding_params']} | "
            f"flops/tok@{T}: causal_fwd={causal_fpt:.0f} causal_3x={3*causal_fpt:.0f} "
            f"lev_fwd={lev_fpt:.0f} lev_3x={3*lev_fpt:.0f} | "
            f"compile+warmup {compile_s:.0f}s, {B}x{T} tokens/step, steps {args.steps}, lr_mult {args.lr_mult}",
            flush=True,
        )
        if args.wandb:
            try:
                import wandb
                # offline by default: never block GPU execution on network uploads
                wb = wandb.init(project="nanotb", name=args.wandb, config=vars(args),
                                mode=os.environ.get("NANOTB_WANDB_MODE", "offline"))
            except Exception as e:   # logging must never kill a run
                print("wandb off:", e, flush=True)
        logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1)

    budget = clock.budget_seconds()
    peak_lr, peak_alr = 0.02 * args.lr_mult, 0.008 * args.lr_mult
    step, losses = 0, []
    _train_curve = []  # nanotb: (step, clock_seconds, loss_tensor) written to train_curve.jsonl after the loop
    last_t = 0.0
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
        if args.time_schedule:
            t_eff = max(step, args.steps * clock.total() / budget)
        f = lr_factor(t_eff, args.steps)
        loss = fwd_bwd(ids, cu, mx)
        st = opt.step(peak_lr * f, peak_alr * f, wait)
        for p in model.parameters():
            p.grad = None
        step += 1
        go = clock.stop()
        ld = loss.detach()
        losses.append(ld)
        if rank == 0:
            _train_curve.append((step, clock.total(), ld))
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
        if not go or step >= args.steps or (args.max_steps and step >= args.max_steps):
            break

    train_s = clock.total()
    # evaluation and checkpoint (not clocked)
    ev = {}
    split = os.path.join(args.data, args.eval_split)
    if os.path.isdir(split):
        el, ntok, nwin = evaluate(model, load_tokens(split), T, rank, world, device, rope, args.eval_windows)
        ev = {"eval_split": args.eval_split, "eval_loss": el, "eval_tokens": ntok, "eval_windows": nwin}
    if rank == 0:
        curve_path = os.path.join(args.out, "train_curve.jsonl")
        if os.path.exists(curve_path):
            os.remove(curve_path)
        if _train_curve:
            curve_losses = torch.stack([x[2] for x in _train_curve]).float().cpu().tolist()
            for (st_i, ts_i, _), ls_i in zip(_train_curve, curve_losses):
                NC.log_train_point(args.out, st_i, ls_i, train_seconds=ts_i)
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
        json.dump({"model": c, "args": vars(args), "param_counts": pcounts,
                   "flops_per_token_32k": {"causal_fwd": causal_fpt, "causal_fwd_bwd": 3 * causal_fpt,
                                           "levanter_fwd": lev_fpt, "levanter_fwd_bwd": 3 * lev_fpt}},
                  open(os.path.join(args.out, "config.json"), "w"), indent=1)
        shutil.copy2(NC.data_tokenizer(args.data), os.path.join(args.out, "tokenizer.json"))
        summ = {"steps": step, "train_seconds": train_s, "step_s_mean": train_s / max(step, 1),
                "compile_s": compile_s, "lr_mult": args.lr_mult, **pcounts, **ev}
        json.dump(summ, open(os.path.join(args.out, "summary.json"), "w"), indent=1)
        print("SUMMARY", json.dumps(summ), flush=True)
    # leave the process group before W&B finishes so rank 0's teardown cannot outlast the NCCL watchdog
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and wb:
        wb.summary.update(summ)
        wb.finish()


if __name__ == "__main__":
    main()
