"""sr-68 Group C Pure-Trunk Scaled Inkling-2-D1280 Trainer (ZERO copy/pointer/TTT).

Builds-on:
  - /opt/start/arch/inkling_2_mini (Inkling 2 Mini looped-core + K/V short-conv + rel-bias + Block AttnRes + MuonH/AdamH)
  - sr-68/exp02a-420m-deep-surf-swa-wolpert-sph2ts (32K CopyTikTok BPE, 10-cat role-weighted data pipeline,
    compile-away SurfaceEmbedding, GoldenEpochResampler, rotating eval-aligned windows, orphan damping)
  - Group B/C anti-memorization & manifold-matched SWA: annealed emb_drop + mlp_drop, decoupled embed_wd=0.03,
    dual-window Frobenius-Sphere SWA evaluated on unseen-repo holdout docs + train-vs-holdout gap logging.
"""
import argparse
import datetime
import json
import math
import os
import shutil
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (
    os.environ.get("NANOTB_ROOT"),
    os.path.dirname(os.path.dirname(HERE)),
    "/opt/start",
    "/workspace",
):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

try:
    from nanotb import clock as _nanotb_clock
except Exception:
    _nanotb_clock = None

import data_pipeline as DP
import lexical as LEX
import model as M


# -------------------------------------------------------------------------------------- CLI Args
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--budget", type=float, default=0.0, help="Explicit wall-clock budget override (s); 0=auto")
    ap.add_argument("--target_budget_s", type=float, default=6850.0, help="Default target train.py wall budget (s)")
    ap.add_argument("--post_reserve_s", type=float, default=280.0, help="Wall-clock reserve for fold + SWA + save")
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))

    # Architecture (Inkling-2-D1280 pure trunk: 264.3M total / 180.5M phys / 360.9M logical non-emb)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8, help="Global windows per step (1x32K per GPU on 8xH100)")
    ap.add_argument("--hidden", type=int, default=1280)
    ap.add_argument("--inter", type=int, default=2560)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--heads", type=int, default=15)
    ap.add_argument("--kv_heads", type=int, default=5)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sliding_window_size", type=int, default=1024)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=int, default=1)
    ap.add_argument("--checkpoint_all", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)

    # Tokenizer + Data pipeline (matches data_pipeline.py contract)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=2800)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=48.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=135.0)
    ap.add_argument("--stratify_shards", type=int, default=8)
    ap.add_argument("--holdout_docs", type=int, default=64)
    ap.add_argument("--train_probe_docs", type=int, default=32)
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--tier_a_frac", type=float, default=0.80)
    ap.add_argument("--repo_alpha", type=float, default=0.55)
    ap.add_argument("--res0_rel", type=float, default=0.35)
    ap.add_argument("--dup_rel", type=float, default=0.30)
    ap.add_argument("--work_match_block", type=int, default=16)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=4096)
    ap.add_argument("--orphan_scale", type=float, default=0.25)

    # 10-Category Role-Weighted Loss (args_synth=1.24 targets uncopied bytes per DIGEST_01.md)
    ap.add_argument("--w_args", type=float, default=1.00)
    ap.add_argument("--w_args_synth", type=float, default=1.24)
    ap.add_argument("--w_args_copy", type=float, default=0.96)
    ap.add_argument("--w_copy_src", type=float, default=0.42)
    ap.add_argument("--w_tc_shell", type=float, default=0.36)
    ap.add_argument("--w_reply", type=float, default=0.28)
    ap.add_argument("--w_think", type=float, default=0.20)
    ap.add_argument("--w_user", type=float, default=0.28)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_tool", type=float, default=0.11)
    ap.add_argument("--anneal_start", type=float, default=0.68)
    ap.add_argument("--anneal_min", type=float, default=0.15)
    ap.add_argument("--ce_chunk", type=int, default=4096)

    # Optimizer (MuonH + AdamH + AdamW with decoupled embed_wd) + Anti-Memorization Regularization
    ap.add_argument("--muon_lr", type=float, default=0.008)
    ap.add_argument("--adam_lr", type=float, default=0.003)
    ap.add_argument("--embed_wd", type=float, default=0.03)
    ap.add_argument("--warmup_frac", type=float, default=0.02)
    ap.add_argument("--decay_start", type=float, default=0.66)
    ap.add_argument("--min_lr_ratio", type=float, default=0.02)
    ap.add_argument("--emb_drop_max", type=float, default=0.04)
    ap.add_argument("--mlp_drop_max", type=float, default=0.05)
    ap.add_argument("--drop_zero_frac", type=float, default=0.88)
    ap.add_argument("--surface_emb", type=int, default=1)

    # Dual-Window Frobenius-Sphere SWA
    ap.add_argument("--swa_start_frac", type=float, default=0.66)
    ap.add_argument("--swa_max_snaps", type=int, default=16)
    ap.add_argument("--log_every", type=int, default=50)
    return ap.parse_args()


# ------------------------------------------------------------------ In-Place Role-Weighted ChunkedCE
class ChunkedWeightedCE(torch.autograd.Function):
    """Exact weighted cross-entropy with zero F.one_hot and zero [N, V] logit-grad buffer.

    Peak transient memory is ONE [chunk, V] FP32 tensor (512 MB at chunk=4096, V=32768).
    Accumulates d(loss)/d(W) in FP32 directly into `gW_out` so its DDP all-reduce can start
    immediately before trunk backward.
    """

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out):
        N, D = h.shape
        V = W32.shape[0]
        W_bf16 = W32.to(h.dtype)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        gh = torch.empty_like(h)
        gW_acc = torch.zeros((V, D), dtype=torch.float32, device=h.device)
        loss = torch.zeros((), dtype=torch.float32, device=h.device)

        for i in range(0, N, chunk):
            j = min(N, i + chunk)
            hi = h[i:j]
            ti = tgt[i:j]
            wi = w[i:j]
            logits = (hi @ W_bf16.t()).float()
            lse = torch.logsumexp(logits, dim=-1)
            tl = logits.gather(1, ti.unsqueeze(1)).squeeze(1)
            loss = loss + ((lse - tl) * wi).sum()

            # In-place softmax minus one-hot (zero extra [C, V] allocation)
            logits.sub_(lse.unsqueeze(1)).exp_()
            rows = torch.arange(j - i, device=h.device)
            logits[rows, ti] -= 1.0
            logits.mul_((wi * inv_n).unsqueeze(1))
            g_chunk = logits.to(h.dtype)
            del logits

            gh[i:j] = g_chunk @ W_bf16
            gW_acc.add_((g_chunk.t() @ hi).float())
            del g_chunk

        gW_out.copy_(gW_acc.to(gW_out.dtype))
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None


# --------------------------------------------------------------- MuonH + AdamH + AdamW (embed_wd)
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


def clip_grads_(grads, max_norm):
    if not grads:
        return torch.zeros(())
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1.0 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1.0 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


class MuonHAdamW:
    """Inkling-2 faithful MuonH (2D block matrices) + AdamH (lm_head) + AdamW (embed with wd, 1D/3D no wd)."""

    def __init__(self, model, embed_wd=0.03, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-20, max_grad_norm=1.0):
        self.m = momentum
        self.b1 = beta1
        self.b2 = beta2
        self.eps = eps
        self.mgn = max_grad_norm

        self.muon = [p for blk in model.layers for _, p in blk.named_parameters() if p.ndim == 2]
        self.buf = [torch.zeros_like(p) for p in self.muon]
        self.groups = {}
        for i, p in enumerate(self.muon):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)

        self.head = model.lm_head.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0

        self.embed = model.embed.weight
        self.other_adam = [p for p in model.parameters() if p.ndim != 2]
        self.adam_params = [self.embed] + self.other_adam

        n_all = sum(p.numel() for p in model.parameters())
        n_assigned = sum(p.numel() for p in self.muon + [self.head] + self.adam_params)
        assert n_assigned == n_all, f"Param mismatch: {n_assigned} != {n_all}"

        param_groups = [
            {"params": [self.embed], "weight_decay": float(embed_wd), "lr": 0.0},
            {"params": self.other_adam, "weight_decay": 0.0, "lr": 0.0},
        ]
        self.adam = torch.optim.AdamW(
            param_groups,
            lr=0.0,
            betas=(beta1, beta2),
            eps=eps,
            fused=self.embed.is_cuda,
        )

    @torch.no_grad()
    def step(self, lr, adam_lr, wait=lambda group: None):
        self.t += 1
        stats = {}

        # 1. MuonH on 2D block matrices (Frobenius hypersphere)
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_grads_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))
        for _, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)

        # 2. AdamH on lm_head (Frobenius hypersphere)
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_grads_([gh], self.mgn)
        _adamh_c(
            self.head,
            gh,
            self.h_mu,
            self.h_nu,
            torch.tensor(lr, device=gh.device, dtype=torch.float32),
            self.b1,
            self.b2,
            torch.tensor(1.0 - self.b1 ** self.t, device=gh.device, dtype=torch.float32),
            torch.tensor(1.0 - self.b2 ** self.t, device=gh.device, dtype=torch.float32),
            self.eps,
        )

        # 3. AdamW on embed (decoupled embed_wd) + 1D/3D params (wd=0)
        wait("adam")
        stats["gnorm_adam"] = clip_grads_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


def allreduce_group(params, world):
    """Coalesced async all-reduce for a list of parameters sharing FP32 dtype (safe for looped core)."""
    if world <= 1 or not params:
        return None
    grads = [p.grad for p in params]
    flat = torch._utils._flatten_dense_tensors(grads)
    work = dist.all_reduce(flat, op=dist.ReduceOp.AVG, async_op=True)
    return (work, flat, grads)


def finish_allreduce(handle):
    if handle is None:
        return
    work, flat, grads = handle
    work.wait()
    unflat = torch._utils._unflatten_dense_tensors(flat, grads)
    torch._foreach_copy_(grads, unflat)


# --------------------------------------------------------------- Holdout & Train-Gap Evaluation
@torch.no_grad()
def eval_docs_agentic_bpb(
    model, toks, cats_mmap, offs, doc_ids, tok_byte_lens, T, device, rank, world, eos_id, max_windows_per_doc=0
):
    """Data-parallel exact 32K sliding-window (stride L//2) AgenticBPB on tool_args (cats 6 & 7)."""
    model.eval()
    W = model.lm_head.weight.to(torch.bfloat16 if device.type == "cuda" else torch.float32)
    stride = max(1, T // 2)
    nll_args = 0.0
    bytes_args = 0.0
    nll_all = 0.0
    bytes_all = 0.0

    my_docs = [int(doc_ids[i]) for i in range(rank, len(doc_ids), world)]
    for d in my_docs:
        s0, s1 = int(offs[d, 0]), int(offs[d, 1])
        L_doc = s1 - s0
        if L_doc < 2:
            continue
        d_toks = np.asarray(toks[s0:s1], dtype=np.int64)
        d_cats = np.asarray(cats_mmap[s0:s1], dtype=np.uint8)
        win_start = 0
        n_win = 0
        while win_start < L_doc - 1:
            if max_windows_per_doc > 0 and n_win >= max_windows_per_doc:
                break
            n_win += 1
            win_end = min(L_doc, win_start + T)
            seg = d_toks[win_start:win_end]
            seg_c = d_cats[win_start:win_end]
            W_len = len(seg)
            if W_len < 2:
                break
            score_from = 0 if win_start == 0 else max(0, W_len - stride)
            ids_t = torch.from_numpy(seg).to(device=device, dtype=torch.long)
            cu, mx = M.doc_boundaries(ids_t.unsqueeze(0), eos_id=eos_id)
            h = model.hidden(ids_t, cu, mx)
            tgt = ids_t[1:]
            h_pred = h[:-1]
            # Evaluate positions p in [score_from, W_len - 2] predicting tgt[p] = seg[p+1]
            p0 = max(0, score_from - 1) if win_start > 0 else 0
            # Exact nanotb stride semantics: tokens with absolute index >= win_start + (0 if win_start==0 else stride)
            if win_start > 0:
                first_scored_tok = min(W_len - 1, stride)
                p0 = max(0, first_scored_tok - 1)
            h_sc = h_pred[p0:]
            t_sc = tgt[p0:]
            c_sc = seg_c[p0 + 1:]
            if h_sc.shape[0] > 0:
                # Chunked exact NLL
                nlls = []
                for k in range(0, h_sc.shape[0], 4096):
                    lg = (h_sc[k:k + 4096].to(W.dtype) @ W.t()).float()
                    nll_k = torch.logsumexp(lg, dim=-1) - lg.gather(1, t_sc[k:k + 4096, None]).squeeze(1)
                    nlls.append(nll_k.cpu().numpy())
                nll_np = np.concatenate(nlls, axis=0)
                t_np = seg[p0 + 1:]
                b_np = tok_byte_lens[t_np]
                nll_all += float(nll_np.sum())
                bytes_all += float(b_np.sum())
                arg_m = (c_sc == 6) | (c_sc == 7)
                if arg_m.any():
                    nll_args += float(nll_np[arg_m].sum())
                    bytes_args += float(b_np[arg_m].sum())
            if win_end >= L_doc:
                break
            win_start += stride

    stats = torch.tensor([nll_args, bytes_args, nll_all, bytes_all], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    na, ba, nl, bl = stats.tolist()
    ln2 = math.log(2.0)
    bpb_args = (na / (max(ba, 1.0) * ln2)) if ba > 0 else float("nan")
    bpb_all = (nl / (max(bl, 1.0) * ln2)) if bl > 0 else float("nan")
    return bpb_args, bpb_all


# --------------------------------------------------------------- Dual-Window Frobenius-Sphere SWA
@torch.no_grad()
def capture_folded_snapshot_cpu(model):
    """Capture BF16 CPU state_dict with SurfaceEmbedding folded cleanly into embed.weight."""
    snap = {}
    for k, v in model.state_dict().items():
        if k == "surface_rows":
            continue
        if k == "embed.weight" and model.surface_rows is not None:
            V = v.shape[0]
            idx = torch.arange(V, device=v.device, dtype=torch.long)
            folded = LEX.surface_embed(idx, v.data, model.surface_rows)
            snap[k] = folded.detach().to(device="cpu", dtype=torch.bfloat16)
        else:
            snap[k] = v.detach().to(device="cpu", dtype=torch.bfloat16)
    return snap


@torch.no_grad()
def build_sphere_swa_state(snaps, weights, sphere_keys):
    """Frobenius-Sphere SWA: re-project MuonH/AdamH 2D matrices onto target Frobenius norm ||W_last||_F."""
    assert len(snaps) == len(weights) and len(snaps) >= 1
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    last = snaps[-1]
    out = {}
    for k in last.keys():
        acc = torch.zeros_like(last[k], dtype=torch.float32)
        for s, wi in zip(snaps, w):
            acc.add_(s[k].float(), alpha=float(wi))
        if k in sphere_keys and acc.ndim == 2:
            target_n = torch.linalg.matrix_norm(last[k].float()).clamp(min=1e-10)
            cur_n = torch.linalg.matrix_norm(acc).clamp(min=1e-10)
            acc.mul_(target_n / cur_n)
        out[k] = acc.to(torch.bfloat16)
    return out


def wsd_cosine_lr_mult(frac: float, warmup: float = 0.02, decay_start: float = 0.66, min_ratio: float = 0.02) -> float:
    f = min(1.0, max(0.0, float(frac)))
    if warmup > 0.0 and f < warmup:
        return max(1e-3, f / warmup)
    if f <= decay_start:
        return 1.0
    t = (f - decay_start) / max(1e-6, 1.0 - decay_start)
    return float(min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * t)))


def resolve_data_dirs(data_arg: str):
    """Support both judge standard `--data /data` (containing `train/` + `tokenizer.json`) and `--data /data/train`."""
    if os.path.isfile(os.path.join(data_arg, "train", "tokens.bin")):
        train_dir = os.path.join(data_arg, "train")
        root_dir = data_arg
    elif os.path.isfile(os.path.join(data_arg, "tokens.bin")):
        train_dir = data_arg
        root_dir = os.path.dirname(os.path.abspath(data_arg))
    else:
        raise FileNotFoundError(f"Could not find tokens.bin under {data_arg} or {data_arg}/train")

    tok_candidates = [
        os.path.join(root_dir, "tokenizer", "tokenizer.json"),
        os.path.join(root_dir, "tokenizer.json"),
        os.path.join(train_dir, "tokenizer.json"),
        os.environ.get("NANOTB_TOKENIZER", ""),
        "/data/tokenizer/tokenizer.json",
        "/task/tokenizer/tokenizer.json",
        "/data/tokenizer.json",
    ]
    for p in tok_candidates:
        if not p:
            continue
        if os.path.isdir(p):
            p = os.path.join(p, "tokenizer.json")
        if os.path.isfile(p):
            return train_dir, p
    raise FileNotFoundError(f"Could not find source tokenizer.json in {tok_candidates}")


# -------------------------------------------------------------------------------------- Main
def main():
    t0 = time.perf_counter()
    args = parse_args()

    # Distributed setup (works on 8xH100 torchrun AND single-process CPU smoke)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = world > 1
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if use_ddp:
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=1800))

    def log(msg):
        if rank == 0:
            dt = time.perf_counter() - t0
            print(f"[{dt:7.1f}s] {msg}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    if _nanotb_clock is not None:
        _nanotb_clock.init(args.out)
        clock_budget = float(_nanotb_clock.budget_seconds())
    else:
        clock_budget = float(args.target_budget_s)

    if args.budget > 0:
        budget_s = min(float(args.budget), clock_budget)
    else:
        budget_s = min(float(args.target_budget_s), clock_budget)

    post_reserve = min(float(args.post_reserve_s), 0.20 * budget_s)
    train_budget_s = max(5.0, budget_s - post_reserve)

    # Smoke-mode overrides when running tiny local CPU tests
    smoke_mode = bool(int(os.environ.get("EXP03_SMOKE", "0")))
    if smoke_mode:
        args.hidden = 64
        args.inter = 128
        args.layers = 12
        args.heads = 6
        args.kv_heads = 2
        args.head_dim = 16
        args.d_rel = 8
        args.rel_extent = 32
        args.sliding_window_size = 32
        args.loop_gate_rank = 16
        args.seq_len = 512
        args.batch = max(1, world)
        args.target_vocab = 1024
        args.tok_fit_docs = 64
        args.holdout_docs = 2
        args.train_probe_docs = 2
        args.ce_chunk = 256
        args.compile = 0
        args.log_every = 1
        args.swa_max_snaps = 3
        if args.max_steps <= 0:
            args.max_steps = 4

    log(
        f"sr-68 exp03_inkling START | world={world} device={device} budget_s={budget_s:.1f} "
        f"train_budget_s={train_budget_s:.1f} post_reserve={post_reserve:.1f} smoke={smoke_mode}"
    )

    # 1. Source corpus + overlapped async metadata scanner
    train_dir, src_tok_path = resolve_data_dirs(args.data)
    src_toks, src_offs = DP.load_source_tokens(train_dir)
    src_dec = DP.SourceDecoder(src_tok_path)
    meta_scanner = DP.AsyncMetadataScanner(train_dir, len(src_offs)) if rank == 0 else None

    # Pre-exclude deterministic subset of docs from tokenizer fitting (anti-leakage for holdout)
    rng_pre = np.random.default_rng(args.seed + 777)
    n_src = len(src_offs)
    n_pre_hold = min(max(2, args.holdout_docs * 2), max(1, n_src // 10))
    pre_hold_src = set(rng_pre.choice(n_src, size=n_pre_hold, replace=False).tolist())

    # 2. Fit fast 32K CopyTikTok tokenizer on rank 0, share across ranks
    tok_path = os.path.join(args.out, "tokenizer.json")
    t_tok0 = time.perf_counter()
    if rank == 0:
        ctok = DP.fit_copy_tokenizer(
            src_toks,
            src_offs,
            src_dec,
            target_vocab=args.target_vocab,
            fit_docs=min(args.tok_fit_docs, max(4, n_src - len(pre_hold_src))),
            seed=args.seed,
            exclude_src_set=pre_hold_src,
            slice_toks=args.tok_fit_slice_toks,
            max_mb=args.tok_fit_max_mb,
            tc_frac=args.tok_fit_tc_frac,
        )
        ctok.save(tok_path)
        log(f"Tokenizer fitted in {time.perf_counter() - t_tok0:.1f}s | vocab={ctok.vocab_size}")
    if use_ddp:
        dist.barrier()
    if rank != 0:
        ctok = M.CopyTikTok.load(tok_path)

    # 3. Multi-rank parallel retokenization + 9-category pre-tagging
    toks, offs, doc_indices, retok_tmp_dir, retok_stats = DP.retokenize_corpus_parallel(
        src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
    )
    tagger = DP.ToolArgsTokenTagger(ctok)
    cats_mmap, pretag_s = DP.pretag_corpus_parallel(
        toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
    )
    probe_counts, w_tc_shell, w_reply, anneal_min = DP.probe_corpus_adaptation(cats_mmap, offs, args)
    log(
        f"Data ready: docs={len(offs)} toks={len(toks)/1e6:.1f}M pretag={pretag_s:.1f}s "
        f"retok={retok_stats}"
    )

    # 4. Metadata + Unseen-Repo Holdout + Train Probe + Selection Plan
    if rank == 0:
        raw_meta, meta_s, meta_err = meta_scanner.join()
        if raw_meta is not None and len(doc_indices) != len(src_offs):
            res_full, repos_full, insts_full = raw_meta
            idx_np = np.asarray(doc_indices, dtype=np.int64)
            meta = (res_full[idx_np], [repos_full[int(i)] for i in idx_np], [insts_full[int(i)] for i in idx_np])
        else:
            meta = raw_meta
        prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DP.compute_prompt_hashes_and_shards(
            toks, offs, tagger, args.stratify_shards, args.seed + 1000
        )
        k_hold = min(args.holdout_docs, max(2, len(offs) // 10))
        holdout_docs = DP.pick_unseen_holdout_docs(offs, meta, prompt_hashes, k_hold, args.seed, args.seq_len)
        holdout_set = set(int(d) for d in holdout_docs)
        p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
            offs,
            meta,
            prompt_hashes,
            holdout_set,
            T=args.seq_len,
            one_win_per_sess=bool(args.one_win_per_sess),
            tier_a_frac=args.tier_a_frac,
            repo_alpha=args.repo_alpha,
            res0_rel=args.res0_rel,
            dup_rel=args.dup_rel,
        )
        # Pick fixed train_probe_docs from high-inclusion training docs to measure memorization gap
        train_candidates = [i for i in range(len(offs)) if i not in holdout_set and p_inc[i] > 0.0]
        rng_tp = np.random.default_rng(args.seed + 4242)
        k_tp = min(args.train_probe_docs, len(train_candidates))
        train_probe_docs = sorted(rng_tp.choice(train_candidates, size=k_tp, replace=False).tolist()) if k_tp > 0 else []
        plan_pkg = (sess_hashes, shard_of, eff_shards, holdout_docs, train_probe_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err)
    else:
        plan_pkg = None

    if use_ddp:
        obj = [plan_pkg]
        dist.broadcast_object_list(obj, src=0)
        plan_pkg = obj[0]
    sess_hashes, shard_of, eff_shards, holdout_docs, train_probe_docs, p_inc, repo_ids, sel_stats, meta_s, meta_err = plan_pkg
    holdout_set = set(int(d) for d in holdout_docs)
    log(
        f"Plan ready: holdout_docs={len(holdout_docs)} train_probe_docs={len(train_probe_docs)} "
        f"meta_s={meta_s:.1f}s err={meta_err} sel={sel_stats}"
    )

    # 5. Build Inkling-2-D1280 model + SurfaceEmbedding + MuonHAdamW
    cfg = dict(M.CONFIG)
    cfg.update(
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        hidden=int(args.hidden),
        inter=int(args.inter),
        layers=int(args.layers),
        loop_start=int(args.loop_start),
        loop_end=int(args.loop_end),
        loop_num_passes=int(args.loop_num_passes),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        qk_l2_clip_threshold=float(2.0 * math.sqrt(args.head_dim)),
        d_rel=int(args.d_rel),
        rel_extent=int(args.rel_extent),
        rel_l2_clip_threshold=float(2.0 * math.sqrt(args.d_rel)),
        sliding_window_size=int(args.sliding_window_size),
        loop_gate_rank=int(args.loop_gate_rank),
        seq_len=int(args.seq_len),
        checkpoint_loop=bool(args.checkpoint_loop),
        checkpoint_all=bool(args.checkpoint_all),
    )

    torch.manual_seed(args.seed)
    model = M.Inkling2Mini(cfg)
    model.init_weights(args.seed)
    model.to(device)

    # Compile-away lexical SurfaceEmbedding (folded back into embed.weight before SWA & export)
    if args.surface_emb:
        surf_rows = LEX.build_surface_rows(
            ctok.pb,
            tagger.canon_lut,
            specials=(ctok.bos_id, ctok.eos_id, tagger.sh_id, tagger.eh_id, tagger.eot_id),
        )
        model.set_surface_rows(surf_rows)
        n_shared = int((surf_rows != torch.arange(ctok.vocab_size)[:, None]).any(dim=1).sum().item())
        log(f"SurfaceEmbedding enabled: {n_shared}/{ctok.vocab_size} tokens share lexical channels")

    pc = model.param_counts()
    log(
        f"Model Inkling-2: total={pc['total_params']/1e6:.2f}M non_emb={pc['non_embed_params']/1e6:.2f}M "
        f"logical_non_emb={pc['logical_non_embed_activations']/1e6:.2f}M"
    )

    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    if args.compile and use_cuda:
        t_c0 = time.perf_counter()
        model.compile_blocks()
        global _adamh_c
        _adamh_c = torch.compile(_adamh)
        log(f"torch.compile hooks registered in {time.perf_counter() - t_c0:.2f}s")

    opt = MuonHAdamW(model, embed_wd=args.embed_wd)
    sphere_keys = set()
    for name, p in model.named_parameters():
        if p.ndim == 2 and (name == "lm_head.weight" or name.startswith("layers.")):
            sphere_keys.add(name)

    # 6. Build GoldenEpochResampler + StageLoader (constant 32K windows, rotating offsets per epoch)
    resampler = DP.GoldenEpochResampler(p_inc, repo_ids, holdout_set, args.seed + 2025)
    epoch_cache = {}
    eff_B = max(world, int(args.batch))
    assert eff_B % world == 0, f"batch={eff_B} must be divisible by world={world}"
    ctx_warmup = min(8192, max(128, args.seq_len // 4))

    def pack_fn(T_win, ep):
        return DP.pack_epoch_sharded_bins(
            offs=offs,
            T=T_win,
            shard_of=shard_of,
            eff_shards=eff_shards,
            resampler=resampler,
            sess_hashes=sess_hashes,
            one_win_per_sess=bool(args.one_win_per_sess),
            ctx_warmup=ctx_warmup,
            epoch=ep,
        )

    loader = DP.StageLoader(
        toks=toks,
        cats_mmap=cats_mmap,
        T=args.seq_len,
        B=eff_B,
        rank=rank,
        world=world,
        data_seed=args.seed + 6060,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        work_match_block=args.work_match_block,
        epoch_cache=epoch_cache,
        pack_fn=pack_fn,
        start_ep=0,
        start_frac=0.0,
        autostart=True,
        orphan_damp=bool(args.orphan_damp),
        orphan_prefix=args.orphan_prefix,
    )

    # Role-weight LUT components (10 categories: 0..8 + 9=orphan_args_copy)
    orphan_w = float(args.orphan_scale) if args.orphan_damp else 1.0
    w_dead_lut = torch.tensor(
        [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    w_ctx_lut = torch.tensor(
        [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0],
        dtype=torch.float32,
        device=device,
    )
    w_src_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_copy_src, 0.0],
        dtype=torch.float32,
        device=device,
    )
    w_args_lut = torch.tensor(
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_args_synth, args.w_args_copy, 0.0, args.w_args_copy * orphan_w],
        dtype=torch.float32,
        device=device,
    )
    tok_byte_lens = np.asarray(ctok.pb_lens, dtype=np.float64)

    # 7. Main Training Loop (wall-clock synchronized across ranks)
    t_loop0 = time.perf_counter()
    train_deadline = t0 + train_budget_s
    train_span = max(1.0, train_deadline - t_loop0)

    swa_snaps = []
    swa_fracs = []
    if args.swa_max_snaps > 1:
        swa_targets = np.linspace(args.swa_start_frac, 0.995, args.swa_max_snaps).tolist()
    else:
        swa_targets = [0.99]
    next_swa_idx = 0
    eval_milestones = [0.50, 0.78] if not smoke_mode else []
    next_eval_idx = 0

    gW_buf = torch.empty_like(model.lm_head.weight)
    step = 0
    toks_seen = 0
    loss_ema = None
    step_t0 = time.perf_counter()
    train_curve_path = os.path.join(args.out, "train_curve.jsonl")

    model.train()
    try:
        while True:
            # Broadcast wall-clock progress frac from rank 0 so all ranks stay in strict lockstep
            if rank == 0:
                now = time.perf_counter()
                if args.max_steps > 0:
                    frac = float(step) / float(args.max_steps)
                    stop_flag = 1 if (step >= args.max_steps or now >= train_deadline) else 0
                else:
                    frac = min(1.0, max(0.0, (now - t_loop0) / train_span))
                    stop_flag = 1 if now >= train_deadline else 0
                ctrl = [frac, float(stop_flag)]
            else:
                ctrl = [0.0, 0.0]

            if use_ddp:
                ctrl_t = torch.tensor(ctrl, dtype=torch.float64, device=device)
                dist.broadcast(ctrl_t, src=0)
                frac, stop_flag = float(ctrl_t[0].item()), int(ctrl_t[1].item())
            else:
                frac, stop_flag = ctrl[0], int(ctrl[1])

            if stop_flag:
                break

            # LR schedule (WSD with cosine tail)
            lr_mult = wsd_cosine_lr_mult(
                frac,
                warmup=args.warmup_frac,
                decay_start=args.decay_start,
                min_ratio=args.min_lr_ratio,
            )
            cur_muon_lr = args.muon_lr * lr_mult
            cur_adam_lr = args.adam_lr * lr_mult

            # Annealed anti-memorization dropout (linearly annealed to 0 by drop_zero_frac)
            if frac < args.drop_zero_frac:
                d_scale = 1.0 - frac / max(1e-6, args.drop_zero_frac)
                model.set_dropout(args.emb_drop_max * d_scale, args.mlp_drop_max * d_scale)
            else:
                model.set_dropout(0.0, 0.0)

            # Anneal dead/context loss weights slightly during final phase toward tool_args
            if frac > args.anneal_start:
                a_t = min(1.0, (frac - args.anneal_start) / max(1e-6, 1.0 - args.anneal_start))
                dead_s = 1.0 - a_t * (1.0 - anneal_min)
                ctx_s = 1.0 - a_t * (1.0 - max(0.35, anneal_min))
            else:
                dead_s = 1.0
                ctx_s = 1.0
            w_lut = w_args_lut + w_src_lut + w_ctx_lut * ctx_s + w_dead_lut * dead_s

            # Fetch next pre-pinned batch
            ids, cu, mx, _pos, _dk, tgt, cat, val = loader.next(device)
            w_tok = w_lut[cat.long()] * val.float()

            # Zero grads
            for p in model.parameters():
                p.grad = None

            # Forward + in-place ChunkedWeightedCE
            h = model.hidden(ids, cu, mx)
            loss = ChunkedWeightedCE.apply(h, model.lm_head.weight, tgt, w_tok, args.ce_chunk, gW_buf)

            # Overlap lm_head grad all-reduce with entire 24-layer trunk backward!
            model.lm_head.weight.grad = gW_buf
            h_head = dist.all_reduce(gW_buf, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            loss.backward()

            # Coalesced async all-reduce for MuonH and AdamW groups (safe for looped core!)
            h_muon = allreduce_group(opt.muon, world)
            h_adam = allreduce_group(opt.adam_params, world)

            def _wait(grp):
                if grp == "muon":
                    finish_allreduce(h_muon)
                elif grp == "head":
                    if h_head is not None:
                        h_head.wait()
                elif grp == "adam":
                    finish_allreduce(h_adam)

            opt_stats = opt.step(cur_muon_lr, cur_adam_lr, wait=_wait)

            step += 1
            toks_seen += eff_B * args.seq_len
            loss_val = float(loss.detach().item())
            loss_ema = loss_val if loss_ema is None else (0.95 * loss_ema + 0.05 * loss_val)

            # Capture SWA snapshot on decay schedule (all ranks stay synced since frac is broadcast)
            while next_swa_idx < len(swa_targets) and frac >= swa_targets[next_swa_idx]:
                if rank == 0:
                    swa_snaps.append(capture_folded_snapshot_cpu(model))
                    swa_fracs.append(frac)
                    log(f"SWA snap #{len(swa_snaps)} captured at step={step} frac={frac:.3f} lr={cur_muon_lr:.5f}")
                next_swa_idx += 1

            # Periodic logging + mid-run train-vs-holdout gap check
            if step == 1 or step % args.log_every == 0:
                dt_win = max(1e-6, time.perf_counter() - step_t0)
                n_log_steps = 1 if step == 1 else args.log_every
                tok_s = (n_log_steps * eff_B * args.seq_len) / dt_win
                step_t0 = time.perf_counter()
                ep_cur, ep_frac = loader.cursor_state(step)
                gn_m = float(opt_stats["gnorm_muon"].item())
                gn_h = float(opt_stats["gnorm_head"].item())
                log(
                    f"step={step:5d} frac={frac:.3f} ep={ep_cur + ep_frac:.2f} "
                    f"loss={loss_val:.4f} ema={loss_ema:.4f} lr={cur_muon_lr:.5f} "
                    f"gn=({gn_m:.2f},{gn_h:.2f}) tok/s={tok_s/1e6:.3f}M toks={toks_seen/1e9:.3f}B"
                )
                if rank == 0:
                    with open(train_curve_path, "a", encoding="utf-8") as cf:
                        cf.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "wall_s": round(time.perf_counter() - t0, 2),
                                    "frac": round(frac, 4),
                                    "epoch": round(ep_cur + ep_frac, 4),
                                    "loss": round(loss_val, 5),
                                    "loss_ema": round(loss_ema, 5),
                                    "lr": round(cur_muon_lr, 6),
                                    "tok_per_s": round(tok_s, 1),
                                    "toks_seen": int(toks_seen),
                                }
                            )
                            + "\n"
                        )

            if next_eval_idx < len(eval_milestones) and frac >= eval_milestones[next_eval_idx]:
                t_ev0 = time.perf_counter()
                h_args, h_all = eval_docs_agentic_bpb(
                    model, toks, cats_mmap, offs, holdout_docs, tok_byte_lens,
                    args.seq_len, device, rank, world, ctok.eos_id,
                )
                tp_args, tp_all = eval_docs_agentic_bpb(
                    model, toks, cats_mmap, offs, train_probe_docs, tok_byte_lens,
                    args.seq_len, device, rank, world, ctok.eos_id,
                )
                log(
                    f"MID-EVAL frac={frac:.2f} step={step} ({time.perf_counter() - t_ev0:.1f}s) | "
                    f"holdout_args={h_args:.5f} train_args={tp_args:.5f} gap={h_args - tp_args:+.5f} "
                    f"(all: hold={h_all:.5f} train={tp_all:.5f})"
                )
                model.train()
                next_eval_idx += 1
    finally:
        loader.stop()

    # 8. Post-training: fold SurfaceEmbedding + Dual-Window Frobenius-Sphere SWA selection
    log(f"Training loop finished at step={step} toks={toks_seen/1e9:.3f}B; running fold + Sphere-SWA...")
    model.set_dropout(0.0, 0.0)
    model.eval()
    model.fold_surface_rows()

    if rank == 0:
        final_snap = capture_folded_snapshot_cpu(model)
        if not swa_snaps or (swa_fracs and swa_fracs[-1] < 0.999):
            swa_snaps.append(final_snap)
            swa_fracs.append(1.0)
        n_s = len(swa_snaps)
        cands = [("last", final_snap)]
        if n_s >= 2:
            for k in (4, 8, 12, n_s):
                kk = min(k, n_s)
                if kk >= 2 and not any(c[0] == f"sph_tail{kk}_unif" for c in cands):
                    sub = swa_snaps[-kk:]
                    cands.append((f"sph_tail{kk}_unif", build_sphere_swa_state(sub, [1.0] * kk, sphere_keys)))
            for k in (8, n_s):
                kk = min(k, n_s)
                if kk >= 3 and not any(c[0] == f"sph_tail{kk}_lin" for c in cands):
                    sub = swa_snaps[-kk:]
                    cands.append((f"sph_tail{kk}_lin", build_sphere_swa_state(sub, list(range(1, kk + 1)), sphere_keys)))
        cand_names = [c[0] for c in cands]
    else:
        cands = []
        cand_names = []

    if use_ddp:
        obj = [cand_names]
        dist.broadcast_object_list(obj, src=0)
        cand_names = obj[0]

    best_name = "last"
    best_bpb = float("inf")
    best_state = None
    swa_results = {}

    eval_max_w = 2 if smoke_mode else 0
    for ci, cname in enumerate(cand_names):
        if rank == 0:
            sd = cands[ci][1]
            model.load_state_dict(sd, strict=True)
        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)
        h_args, h_all = eval_docs_agentic_bpb(
            model, toks, cats_mmap, offs, holdout_docs, tok_byte_lens,
            args.seq_len, device, rank, world, ctok.eos_id, max_windows_per_doc=eval_max_w,
        )
        swa_results[cname] = {"holdout_args_bpb": round(h_args, 6), "holdout_all_bpb": round(h_all, 6)}
        log(f"SWA cand {cname:18s}: holdout_args_bpb={h_args:.5f} (all={h_all:.5f})")
        cand_score = h_args if math.isfinite(h_args) else h_all
        if cand_score < best_bpb:
            best_bpb = cand_score
            best_name = cname
            if rank == 0:
                best_state = cands[ci][1]

    # Load winning weights and measure final train-vs-holdout memorization gap
    if rank == 0 and best_state is not None:
        model.load_state_dict(best_state, strict=True)
    if use_ddp:
        for p in model.parameters():
            dist.broadcast(p.data, src=0)

    tp_args, tp_all = eval_docs_agentic_bpb(
        model, toks, cats_mmap, offs, train_probe_docs, tok_byte_lens,
        args.seq_len, device, rank, world, ctok.eos_id, max_windows_per_doc=eval_max_w,
    )
    log(
        f"SWA WINNER={best_name} | holdout_args_bpb={best_bpb:.5f} train_args_bpb={tp_args:.5f} "
        f"mem_gap={best_bpb - tp_args:+.5f}"
    )

    # 9. Save model.pt + summary & clean up temp cache
    if rank == 0:
        out_sd = {k: v.detach().to(device="cpu", dtype=torch.bfloat16) for k, v in model.state_dict().items() if k != "surface_rows"}
        ckpt_path = os.path.join(args.out, "model.pt")
        torch.save({"config": cfg, "model": out_sd}, ckpt_path)
        summary = {
            "arch": "inkling_2_d1280_pure_trunk",
            "steps": int(step),
            "toks_seen": int(toks_seen),
            "wall_s": round(time.perf_counter() - t0, 2),
            "param_counts": pc,
            "swa_winner": best_name,
            "holdout_args_bpb": round(best_bpb, 6),
            "train_args_bpb": round(tp_args, 6),
            "mem_gap": round(best_bpb - tp_args, 6),
            "swa_results": swa_results,
        }
        with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as sf:
            json.dump(summary, sf, indent=2)
        log(f"Saved {ckpt_path} ({os.path.getsize(ckpt_path)/1e6:.1f} MB) | wall={summary['wall_s']}s")

    if use_ddp:
        dist.barrier()

    # Clean up temporary retokenization mmap directory
    if rank == 0 and retok_tmp_dir and os.path.isdir(retok_tmp_dir):
        try:
            shutil.rmtree(retok_tmp_dir, ignore_errors=True)
        except Exception:
            pass

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
