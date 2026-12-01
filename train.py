"""exp05-varloop-coremoe: Pass-Conditioned Core-Only Shared+Routed Softcapped-SwiGLU MoE inside
Asymmetric Variable-Depth Inkling-VarLoop (3 dense prelude + 6 looped Core-MoE [1 shared @ 1024 + Top-2 of 8
routed @ 1024, exact I_active=3072] + 3 dense coda, ~365M phys / ~668M log@p3 / ~1.07B log@p5).
Pure-Trunk Rule-1 compliant (ZERO copy/pointer/TTA overhead):
- Zero-sync 16-row-aligned Hopper SM90 F.grouped_mm (train) + exact token-wise F.linear (eval)
- Pass-conditioned bounded cosine-sigmoid SqrtGate router + DDP-synced loss-free dynamic bias (frozen at SWA)
- Per-expert batched 3D InklingMuonH + Straight-to-Zero 1-sqrt WSD cooldown + late-cooldown AdamH beta2 elevation
- Two-Phase Quality Annealing (res0_rel 0.85 -> 0.35 in cooldown) + Dual-Window Frobenius-Sphere SWA (broad + tail)
- Free Multi-Depth Recurrent Self-Ensemble calibrated on unseen resolved=1 singleton-repo holdout.

Run:
    torchrun --standalone --nproc_per_node=8 train.py --data <dir> --out <dir> --seed <int>
"""
import argparse
import copy
import datetime
import gc
import json
import math
import os
import shutil
import signal
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
for _p in (
    os.environ.get("NANOTB_ROOT"),
    os.path.dirname(os.path.dirname(HERE)),
    os.path.abspath(os.path.join(HERE, "..", "..", "..")),
    "/opt/start",
):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock  # noqa: E402
import model as M  # noqa: E402
import data_utils as DU  # noqa: E402
import calibrate_stack as CS  # noqa: E402


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)

    # Architecture (Inkling-VarLoop + Pass-Conditioned Core-MoE: 3 prelude + 6 Core-MoE + 3 coda, D=1024, I_active=3072)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=3072)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--block_size", type=int, default=3)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_num_passes", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)

    # Pass-Conditioned Core-Only MoE (set --moe_enable 0 for exact dense I=3072 ablation)
    ap.add_argument("--moe_enable", type=int, default=1)
    ap.add_argument("--moe_num_experts", type=int, default=8)
    ap.add_argument("--moe_top_k", type=int, default=2)
    ap.add_argument("--moe_shared_inter", type=int, default=1024)
    ap.add_argument("--moe_expert_inter", type=int, default=1024)
    ap.add_argument("--moe_max_passes", type=int, default=5)
    ap.add_argument("--moe_router_tau", type=float, default=4.0)
    ap.add_argument("--moe_bias_lr", type=float, default=0.015)
    ap.add_argument("--moe_bias_lr_min", type=float, default=0.002)

    # Asymmetric VarLoop pass curriculum (ablation-ready: asymmetric | official | fixed3)
    ap.add_argument("--pass_mode", default="asymmetric", choices=("asymmetric", "official", "fixed3"))
    ap.add_argument("--pass_switch_frac", type=float, default=0.55)

    # Context & batching (constant N=32768/GPU across Stage-1 16K*2 -> Stage-2 32K*1: zero torch.compile recompiles)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)  # 8 x 32K = 262,144 tok/step on 8xH100
    ap.add_argument("--prog_2stage", type=int, default=1)
    ap.add_argument("--stage1_end", type=float, default=0.30)

    # Tokenizer (IsoHomoCopy 32K CopyTikTok fitted inside timed run on --data/train ONLY)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--tok_fit_docs", type=int, default=1200)
    ap.add_argument("--tok_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_max_mb", type=float, default=76.0)
    ap.add_argument("--tok_tc_frac", type=float, default=0.10)
    ap.add_argument("--tok_pat", default="iso_homo_copy", choices=("iso_homo_copy", "line_indent"))
    ap.add_argument("--retok_max_s", type=float, default=45.0)

    # Data curation (Group-B TM-SARS + Adaptive Jittered Multi-Window Coverage) & role-weighted loss
    ap.add_argument("--one_win_per_sess", type=int, default=0)
    ap.add_argument("--ctx_warmup", type=int, default=4096)
    ap.add_argument("--tier_a_frac", type=float, default=1.0)
    ap.add_argument("--repo_alpha", type=float, default=0.25)
    ap.add_argument("--res0_rel", type=float, default=0.85)
    ap.add_argument("--res0_rel_cd", type=float, default=0.35)
    ap.add_argument("--dup_rel", type=float, default=0.35)
    ap.add_argument("--n_shards", type=int, default=4)
    ap.add_argument("--work_match_block", type=int, default=8)
    ap.add_argument("--orphan_damp", type=int, default=1)
    ap.add_argument("--orphan_prefix", type=int, default=1024)
    ap.add_argument("--orphan_scale", type=float, default=0.40)

    # 10-category role weights (sr-69/exp03 a4: -0.0170 BPB real H100 + sr-40 Inkling-2 2/2:
    # high context weights in plateau, annealed 1.0 -> 0.15 over [0.60, 1.00] so spherical MuonH sharpens on tool_args)
    ap.add_argument("--w_tool", type=float, default=0.33)
    ap.add_argument("--w_sys", type=float, default=0.04)
    ap.add_argument("--w_user", type=float, default=0.50)
    ap.add_argument("--w_think", type=float, default=0.50)
    ap.add_argument("--w_reply", type=float, default=0.50)
    ap.add_argument("--w_tc_shell", type=float, default=0.75)
    ap.add_argument("--w_args", type=float, default=1.0)
    ap.add_argument("--w_args_copy", type=float, default=1.0)
    ap.add_argument("--w_copy_src", type=float, default=0.45)
    ap.add_argument("--anneal_start", type=float, default=0.60)
    ap.add_argument("--anneal_min", type=float, default=0.15)

    # Lexical fold-away FullRankSurfaceEmb + annealed head dropout
    ap.add_argument("--use_surface_emb", type=int, default=1)
    ap.add_argument("--surf_emb_alpha", type=float, default=0.25)
    ap.add_argument("--head_drop", type=float, default=0.04)

    # Optimizer & schedule (Per-Expert 3D MuonH + AdamH + Split AdamW, Straight-to-Zero 1-sqrt WSD cooldown)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "0.55")))
    ap.add_argument("--embed_wd", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=30)
    ap.add_argument("--wsd_decay", type=float, default=0.25)
    ap.add_argument("--wsd_mode", default="sqrt", choices=("sqrt", "linear"))
    ap.add_argument("--min_lr_frac", type=float, default=0.015)
    ap.add_argument("--beta2_cd", type=float, default=0.988)
    ap.add_argument("--max_grad_norm", type=float, default=1.0)

    # Dual-Window Frobenius-Sphere SWA (broad cooldown [0.78..1.00] + tail [0.90..1.00], gated vs final)
    ap.add_argument("--use_swa", type=int, default=1)
    ap.add_argument("--swa_start_frac", type=float, default=0.78)
    ap.add_argument("--swa_max_ckpts", type=int, default=24)
    ap.add_argument("--swa_tail_start_frac", type=float, default=0.90)
    ap.add_argument("--swa_tail_max_ckpts", type=int, default=16)

    # Post-training holdout calibration (Rule 1 Pure-Trunk defaults: ZERO pointer / TTA / RenderCopy)
    ap.add_argument("--n_holdout", type=int, default=32)
    ap.add_argument("--n_ptr_fit", type=int, default=160)
    ap.add_argument("--use_self_ens", type=int, default=1)
    ap.add_argument("--use_pointer", type=int, default=0)
    ap.add_argument("--ptr_iters", type=int, default=140)
    ap.add_argument("--use_tta", type=int, default=0)
    ap.add_argument("--use_rendercopy", type=int, default=0)
    ap.add_argument("--post_cal_reserve_s", type=float, default=540.0)
    ap.add_argument("--target_train_wall", type=float, default=0.0)
    ap.add_argument("--gap_probe", type=int, default=1)

    # Runtime / execution flags
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=25)
    return ap.parse_args()


# --------------------------------------------------------------------------------------------- Chunked CE (Group-D Indexed)
def _ce_chunk(h, W, tgt, w, inv_n, out):
    logits = (h @ W.t()).float()
    lse = torch.logsumexp(logits, -1)
    tl = logits.gather(1, tgt[:, None]).squeeze(1)
    loss = ((lse - tl) * w).sum()
    p = torch.exp(logits - lse[:, None])
    # Group-D indexed CE (sr-53 #2f592c3): subtract 1 only at target column without allocating dense [chunk, V] one-hot
    p.scatter_add_(1, tgt[:, None], torch.full((tgt.shape[0], 1), -1.0, dtype=p.dtype, device=p.device))
    out.copy_((p * (w * inv_n)[:, None]).to(h.dtype))
    return loss


_ce_chunk_c = None


class ChunkedCE(torch.autograd.Function):
    """Memory-lean chunked cross-entropy with fused lm_head matmul (CUDA BF16 & CPU FP32 safe)."""

    @staticmethod
    def forward(ctx, h, W32, tgt, w, chunk, gW_out):
        W = W32.to(h.dtype)
        inv_n = 1.0 / w.sum().clamp(min=1.0)
        f = (_ce_chunk_c if (h.is_cuda and _ce_chunk_c is not None) else _ce_chunk)
        g = torch.empty(h.shape[0], W.shape[0], dtype=h.dtype, device=h.device)
        loss = torch.zeros((), device=h.device, dtype=torch.float32)
        for i in range(0, h.shape[0], chunk):
            loss = loss + f(h[i : i + chunk], W, tgt[i : i + chunk], w[i : i + chunk], inv_n, g[i : i + chunk])
        gW_out.copy_((g.t() @ h).to(gW_out.dtype))
        gh = g @ W
        del g
        ctx.save_for_backward(gh)
        return loss * inv_n

    @staticmethod
    def backward(ctx, go):
        (gh,) = ctx.saved_tensors
        return gh * go.to(gh.dtype), None, None, None, None, None


# --------------------------------------------------------------------------------------------- MuonH + AdamH + Split AdamW
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def newton_schulz(G, steps: int = 5, eps: float = 1e-5):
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


def clip_(grads, max_norm: float):
    valid = [g for g in grads if g is not None]
    if not valid:
        return torch.tensor(0.0)
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(valid)))
    torch._foreach_mul_(valid, torch.clamp(max_norm / norm.clamp(min=1e-12), max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    # Group-D private-buffer AdamH (sr-53/inkling-adamh-buffer@c7a3abde): bit-identical, 2x faster & -500MiB RSS
    mu.lerp_(g, 1.0 - b1)
    nu.lerp_(g * g, 1.0 - b2)
    den = (nu / bc2).sqrt_().add_(eps)
    u = (mu / bc1).div_(den)
    del den
    P = W[None]
    u = u[None]
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(u, keepdim=True).clamp_(min=1e-10)
    u.mul_(lr).mul_(pn).div_(un)
    P.sub_(u)
    P.div_(torch.linalg.matrix_norm(P, keepdim=True).clamp_(min=1e-10)).mul_(pn)


_adamh_c = _adamh


_EXPERT_3D_SUFFIXES = ("expert_gate", "expert_up", "expert_down")


def _is_muon_param(name: str, p: torch.Tensor) -> bool:
    if p.ndim == 2:
        return True
    return p.ndim == 3 and name.endswith(_EXPERT_3D_SUFFIXES)


class InklingMuonH:
    """Official Inkling MuonH (2D block matrices + per-expert 3D MoE matrices batched in one NS call) +
    AdamH (lm_head, tracking row Fisher, supporting late-cooldown beta2 elevation) +
    Split AdamW (`embed_wd` on `embed` & `surf_emb`, `0.0` WD on 1D/3D norms, scales, queries, sconv, router_w)."""

    def __init__(self, model, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-12, max_grad_norm=1.0, embed_wd=0.0):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        mats = [p for blk in model.layers for n, p in blk.named_parameters() if _is_muon_param(n, p)]
        self.muon = mats
        self.buf = [torch.zeros_like(p) for p in mats]
        self.groups = {}
        for i, p in enumerate(mats):
            key = tuple(sorted(p.shape[-2:]))
            self.groups.setdefault(key, []).append(i)

        self.head = model.lm_head.weight
        self.h_mu = torch.zeros_like(self.head)
        self.h_nu = torch.zeros_like(self.head)
        self.t = 0

        emb_params = [model.embed.weight]
        if getattr(model, "surf_emb", None) is not None:
            emb_params.extend(list(model.surf_emb.parameters()))
        emb_ids = {id(p) for p in emb_params}
        muon_ids = {id(p) for p in mats}
        head_id = id(self.head)
        other_params = [
            p for p in model.parameters()
            if id(p) not in muon_ids and id(p) not in emb_ids and id(p) != head_id
        ]
        self.adam_params = emb_params + other_params
        n_all = sum(p.numel() for p in model.parameters())
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == n_all, "Optimizer parameter coverage mismatch!"

        param_groups = [
            {"params": emb_params, "lr": 0.0, "weight_decay": float(embed_wd)},
            {"params": other_params, "lr": 0.0, "weight_decay": 0.0},
        ]
        self.adam = torch.optim.AdamW(
            param_groups, lr=0.0, betas=(beta1, beta2), eps=eps, fused=model.embed.weight.is_cuda,
        )

    @torch.no_grad()
    def build_head_fisher_precond(self, prior_alpha: float = 4.0) -> torch.Tensor:
        bc2 = max(1e-6, 1.0 - (self.b2 ** max(1, self.t)))
        row_v = self.h_nu.detach().float().mean(dim=-1) / bc2
        pos = row_v[row_v > 0]
        if pos.numel() >= 16 and prior_alpha > 0.0:
            med_v = max(float(pos.median().item()), 1e-30)
            rel = (row_v / med_v).clamp(min=0.0, max=256.0)
            return torch.rsqrt(1.0 + float(prior_alpha) * rel).contiguous()
        return torch.ones_like(row_v).contiguous()

    @torch.no_grad()
    def step(self, lr: float, adam_lr: float, wait=lambda group: None, beta2_cur: float = None):
        self.t += 1
        b2 = self.b2 if beta2_cur is None else float(beta2_cur)
        stats = {}
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn)
        if lr > 0.0:
            torch._foreach_mul_(self.buf, self.m)
            torch._foreach_add_(self.buf, g)
            # Group-D bit-exact Nesterov temporary reuse (sr-56/inkling-nesterov-temp@b66ef409): saves ~1.08 GB churn/step
            upd = torch._foreach_mul(self.buf, self.m)
            torch._foreach_add_(upd, g)
            for _, idx in self.groups.items():
                ps = [self.muon[i] for i in idx]
                tr = [p.shape[-2] > p.shape[-1] for p in ps]
                splits = [p.shape[0] if p.ndim == 3 else 1 for p in ps]
                U_list = []
                P_list = []
                for i, p, t in zip(idx, ps, tr):
                    ui = upd[i].mT if t else upd[i]
                    pi = p.mT if t else p
                    if p.ndim == 2:
                        ui = ui.unsqueeze(0)
                        pi = pi.unsqueeze(0)
                    U_list.append(ui)
                    P_list.append(pi)
                U = torch.cat(U_list, dim=0)
                P = torch.cat(P_list, dim=0)
                newP = norm_preserving(P, newton_schulz(U), lr)
                # Group-D batched parameter writeback (sr-56/inkling-group-writeback@cd6bb785)
                dsts = [p.mT if t else p for p, t in zip(ps, tr)]
                srcs = [q[0] if p.ndim == 2 else q for p, q in zip(ps, newP.split(splits, dim=0))]
                torch._foreach_copy_(dsts, srcs)

        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        if lr > 0.0:
            f_ah = _adamh_c if gh.is_cuda else _adamh
            f_ah(
                self.head, gh, self.h_mu, self.h_nu,
                torch.tensor(lr, device=gh.device), self.b1, torch.tensor(b2, device=gh.device),
                torch.tensor(1.0 - self.b1 ** self.t, device=gh.device),
                torch.tensor(1.0 - b2 ** self.t, device=gh.device),
                self.eps,
            )

        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
            grp["betas"] = (self.b1, b2)
        self.adam.step()
        return stats


def clock_wsd_schedule(step: int, t_frac: float, peak_lr: float, warmup_steps: int, wsd_decay: float,
                       min_lr_frac: float, anneal_start: float, anneal_min: float, wsd_mode: str = "sqrt"):
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        decay_curve = math.sqrt(cd_prog) if wsd_mode == "sqrt" else cd_prog
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * decay_curve)
    lr = peak_lr * min(warm, wsd_f)
    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    return lr, af, cd_prog


class FrobeniusSphereSWA:
    """Maintains a running CPU FP32 mean of weights over a cooldown window and retracts MuonH/AdamH
    2D matrices AND per-expert 3D MoE matrices back onto their exact Frobenius spheres."""

    def __init__(self, sphere_keys: set, max_ckpts: int = 8):
        self.sphere_keys = set(sphere_keys)
        self.max_ckpts = int(max_ckpts)
        self.acc = None
        self.n = 0
        self.norms = {}

    @torch.no_grad()
    def add(self, model):
        sd = model.state_dict()
        if self.acc is None:
            self.acc = {k: v.detach().float().cpu().clone() for k, v in sd.items()}
            for k in self.sphere_keys:
                if k in self.acc and self.acc[k].ndim in (2, 3):
                    self.norms[k] = torch.linalg.matrix_norm(self.acc[k], keepdim=True)
            self.n = 1
        else:
            for k, v in sd.items():
                self.acc[k].add_(v.detach().float().cpu())
            self.n += 1

    @torch.no_grad()
    def build_state_dict(self, device):
        assert self.n > 0 and self.acc is not None
        out = {}
        inv_n = 1.0 / float(self.n)
        for k, v in self.acc.items():
            avg = v * inv_n
            if k in self.norms and avg.ndim in (2, 3):
                cur_n = torch.linalg.matrix_norm(avg, keepdim=True).clamp(min=1e-10)
                avg = avg * (self.norms[k] / cur_n)
            out[k] = avg.to(device=device)
        return out


def _cleanup_retok_dir(tmp_dir: str, rank: int):
    if rank == 0 and tmp_dir and os.path.isdir(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    args = parse()
    t_wall0 = time.perf_counter()

    use_ddp = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if use_ddp:
        dist.init_process_group(
            "nccl" if torch.cuda.is_available() else "gloo",
            timeout=datetime.timedelta(minutes=30),
        )
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0

    if torch.cuda.is_available():
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    if rank == 0:
        os.makedirs(args.out, exist_ok=True)
    if use_ddp:
        dist.barrier()

    smoke_mode = (0 < args.max_steps <= 20)
    retok_tmp_dir = ""
    _run_ok = False
    loader = None
    try:
        train_dir = os.path.join(args.data, "train")
        src_toks, src_offs = DU.load_source_tokens(train_dir)
        tok_src_path = M.resolve_tokenizer_path(args.data)
        src_dec = DU.SourceDecoder(tok_src_path)

        # 1. Start async metadata scanner (strictly on --data/train; starts immediately in __init__)
        scanner = DU.AsyncMetadataScanner(train_dir, len(src_offs), timeout_s=240.0) if (rank == 0 and not smoke_mode) else None

        # 2. Fit IsoHomoCopy 32K CopyTikTok tokenizer inside timed run on --data/train ONLY
        pat_str = M.ISO_HOMO_COPY_BPE_PAT if args.tok_pat == "iso_homo_copy" else M.LINE_INDENT_BPE_PAT
        t_tok0 = time.perf_counter()
        if rank == 0:
            fit_docs = min(args.tok_fit_docs, 48 if smoke_mode else args.tok_fit_docs)
            ctok = DU.fit_copy_tokenizer(
                src_toks, src_offs, src_dec,
                target_vocab=args.vocab, fit_docs=fit_docs, seed=args.seed,
                pat_str=pat_str, slice_toks=args.tok_slice_toks,
                max_mb=(8.0 if smoke_mode else args.tok_max_mb), tc_frac=args.tok_tc_frac,
            )
            ctok.save(os.path.join(args.out, "custom_tok.json"))
            tok_blob = ctok.to_dict()
        else:
            tok_blob = None
        if use_ddp:
            bcast = [tok_blob]
            dist.broadcast_object_list(bcast, src=0)
            tok_blob = bcast[0]
        if rank != 0:
            ctok = M.CopyTikTok.from_dict(tok_blob)
        t_tok_fit = round(time.perf_counter() - t_tok0, 2)
        if rank == 0:
            print(f"[tok] CopyTikTok fitted vocab={ctok.vocab_size} pat={args.tok_pat} wall={t_tok_fit:.1f}s", flush=True)

        # 3. Parallel retokenization + pre-tagging of --data/train
        toks, offs, doc_indices, retok_tmp_dir, retok_stats = DU.retokenize_corpus_parallel(
            src_toks, src_offs, src_dec, ctok, args, rank, world, use_ddp
        )
        tagger = DU.ToolArgsTokenTagger(ctok)
        cats_mmap, pretag_s = DU.pretag_corpus_parallel(
            toks, offs, tagger, ctok.eos_id, retok_tmp_dir, rank, world, use_ddp
        )
        probe_counts, w_tc_shell, w_reply, anneal_min = DU.probe_corpus_adaptation(cats_mmap, offs, args)

        # 4. Collect train metadata + split unseen resolved=1 holdout & Group-B TM-SARS plan
        meta = None
        meta_s, meta_err = 0.0, None
        if rank == 0:
            meta_full, meta_s, meta_err = scanner.join() if scanner is not None else (None, 0.0, "smoke_skip")
            if meta_full is not None and len(doc_indices) < len(src_offs):
                ra, rp, ri, rl, rs = DU._unpack_meta(meta_full, len(src_offs))
                meta = (
                    ra[doc_indices],
                    [rp[i] for i in doc_indices],
                    [ri[i] for i in doc_indices],
                    [rl[i] for i in doc_indices],
                    [rs[i] for i in doc_indices],
                )
            else:
                meta = meta_full
            prompt_hashes, sess_hashes, shard_of, n_prompts, eff_shards = DU.compute_prompt_hashes_and_shards(
                toks, offs, tagger, args.n_shards, args.seed
            )
            n_hold = min(args.n_holdout, 6 if smoke_mode else args.n_holdout)
            n_pfit = min(args.n_ptr_fit, 8 if smoke_mode else args.n_ptr_fit) if args.use_pointer else 0
            hold_all = DU.pick_unseen_holdout_docs(offs, meta, prompt_hashes, n_hold + n_pfit, args.seed, args.seq_len)
            holdout_docs = sorted(hold_all[:n_hold])
            ptr_fit_docs = sorted(hold_all[n_hold : n_hold + n_pfit])
            holdout_set = set(holdout_docs) | set(ptr_fit_docs)
            p_inc, repo_ids, sel_stats = DU.compute_selection_plan(
                offs, meta, prompt_hashes, holdout_set, args.seq_len,
                bool(args.one_win_per_sess), args.tier_a_frac, args.repo_alpha, args.res0_rel, args.dup_rel,
                ctx_warmup=int(args.ctx_warmup),
            )
            if float(args.res0_rel_cd) < float(args.res0_rel) - 1e-6:
                p_inc_cd, _, sel_stats_cd = DU.compute_selection_plan(
                    offs, meta, prompt_hashes, holdout_set, args.seq_len,
                    bool(args.one_win_per_sess), args.tier_a_frac, args.repo_alpha, args.res0_rel_cd, args.dup_rel,
                    ctx_warmup=int(args.ctx_warmup),
                )
            else:
                p_inc_cd, sel_stats_cd = None, None
            # Pick 8 resolved=1 train probe docs for memorization-gap tracking (train_res1 vs val_res1)
            ra_m, _, _, _, _ = DU._unpack_meta(meta, len(offs))
            rng_p = np.random.default_rng((args.seed, 90909))
            cand_tr = [i for i in range(len(offs)) if (i not in holdout_set) and p_inc[i] >= 0.5 and (ra_m[i] == 1 or not np.any(ra_m == 1))]
            if not cand_tr:
                cand_tr = [i for i in range(len(offs)) if i not in holdout_set]
            rng_p.shuffle(cand_tr)
            train_probe_docs = sorted(int(x) for x in cand_tr[:min(8, len(cand_tr))])
            plan_pkg = (
                sess_hashes, shard_of, eff_shards, p_inc, p_inc_cd, repo_ids,
                holdout_docs, ptr_fit_docs, train_probe_docs, sel_stats, sel_stats_cd,
            )
        else:
            plan_pkg = None
        if use_ddp:
            bcast = [plan_pkg]
            dist.broadcast_object_list(bcast, src=0)
            plan_pkg = bcast[0]
        (
            sess_hashes, shard_of, eff_shards, p_inc, p_inc_cd, repo_ids,
            holdout_docs, ptr_fit_docs, train_probe_docs, sel_stats, sel_stats_cd,
        ) = plan_pkg
        holdout_set = set(holdout_docs) | set(ptr_fit_docs)

        holdout_texts = []
        for d_i in holdout_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            holdout_texts.append(s_txt)

        train_probe_texts = []
        for d_i in train_probe_docs:
            src_i = int(doc_indices[d_i])
            slo, shi = int(src_offs[src_i, 0]), int(src_offs[src_i, 1])
            s_txt, _, _ = src_dec.decode_body(src_toks, slo, shi)
            train_probe_texts.append(s_txt)

        if rank == 0:
            print(
                f"[data] docs={len(offs)} retok={retok_stats} pretag={pretag_s:.1f}s meta={meta_s:.1f}s err={meta_err} "
                f"holdout={len(holdout_docs)} ptr_oos={len(ptr_fit_docs)} sel={sel_stats}",
                flush=True,
            )

        # 5. Clock budget & stage schedule (constant N=32768/GPU across Stage-1 16K*2 -> Stage-2 32K*1!)
        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        has_post_cal = bool(args.use_self_ens or args.use_pointer or args.use_tta or args.use_rendercopy)
        reserve_s = float(args.post_cal_reserve_s) if (has_post_cal and not smoke_mode) else 10.0

        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        if args.prog_2stage and T_final >= 512 and (args.max_steps == 0 or args.max_steps >= 6):
            stages = [
                (max(128, T_final // 2), B_final * 2, float(args.stage1_end)),
                (T_final, B_final, 2.0),
            ]
        else:
            stages = [(T_final, B_final, 2.0)]

        resampler = DU.GoldenEpochResampler(p_inc, repo_ids, holdout_set, seed=args.seed + 777)
        resampler_cd = (
            DU.GoldenEpochResampler(p_inc_cd, repo_ids, holdout_set, seed=args.seed + 1777)
            if p_inc_cd is not None else None
        )
        active_resampler = [resampler]
        qa_swapped = False

        def pack_fn(T_stage: int, ep: int):
            cw = min(int(args.ctx_warmup), T_stage // 4)
            return DU.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, active_resampler[0], sess_hashes,
                one_win_per_sess=bool(args.one_win_per_sess), ctx_warmup=cw, epoch=ep,
            )

        epoch_cache = {}
        for (T_s, _, _) in stages:
            if (T_s, 0) not in epoch_cache:
                epoch_cache[(T_s, 0)] = pack_fn(T_s, 0)

        # 6. Build InklingVarLoop (+ Pass-Conditioned Core-MoE) + fold-away FullRankSurfaceEmb
        torch.manual_seed(args.seed)
        mcfg = dict(
            M.CONFIG,
            vocab=ctok.vocab_size,
            bos_id=ctok.bos_id,
            eos_id=ctok.eos_id,
            hidden=args.hidden,
            inter=args.inter,
            layers=args.layers,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            seq_len=T_final,
            sliding_window_size=args.sliding_window,
            d_rel=args.d_rel,
            rel_extent=args.rel_extent,
            sconv_kernel_size=args.sconv_kernel,
            n_layers_per_attn_res_block=args.block_size,
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            loop_num_passes=args.loop_num_passes,
            loop_gate_rank=args.loop_gate_rank,
            moe_enable=bool(args.moe_enable),
            moe_num_experts=int(args.moe_num_experts),
            moe_top_k=int(args.moe_top_k),
            moe_shared_inter=int(args.moe_shared_inter),
            moe_expert_inter=int(args.moe_expert_inter),
            moe_max_passes=int(args.moe_max_passes),
            moe_router_tau=float(args.moe_router_tau),
        )
        model = M.InklingVarLoop(mcfg).to(device)
        model.init_weights(args.seed)
        if int(args.use_surface_emb):
            model.attach_surface_emb(
                ctok.pb, tagger.canon_lut, specials=ctok.special_ids, alpha=float(args.surf_emb_alpha)
            )
            if rank == 0:
                print(
                    f"[lexical] FullRankSurfaceEmb attached: alpha={args.surf_emb_alpha} groups={model.surf_emb.counts}",
                    flush=True,
                )

        if use_ddp:
            for p in model.parameters():
                dist.broadcast(p.data, src=0)

        global _ce_chunk_c, _adamh_c
        if args.compile and device.type == "cuda":
            try:
                torch._dynamo.config.recompile_limit = max(64, int(torch._dynamo.config.recompile_limit))
                torch._dynamo.config.cache_size_limit = max(64, int(torch._dynamo.config.cache_size_limit))
            except Exception:
                pass
            M.compile_blocks()
            _ce_chunk_c = torch.compile(_ce_chunk)
            _adamh_c = torch.compile(_adamh)

        # Step-0 live H100 equivalence + speed autotune: zero-spill stock Triton vs sr-72/d-inkling-attn@46e506c8
        if device.type == "cuda":
            import inkling_triton as IT
            IT.autotune_inkling_attn(
                N=int(stages[-1][0]), H=int(args.heads), KV=int(args.kv_heads), HD=int(args.head_dim),
                DR=int(args.d_rel), REL=int(args.rel_extent), WINDOW=int(args.sliding_window),
                device=device, is_ddp=use_ddp, rank=rank, log_fn=lambda msg: print(msg, flush=True),
            )

        opt = InklingMuonH(
            model, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-12,
            max_grad_norm=args.max_grad_norm, embed_wd=args.embed_wd,
        )
        pc = model.param_counts()

        # Async DDP gradient hooks (identical to official Inkling trainer)
        gW = torch.zeros_like(model.lm_head.weight)
        group_of = {}
        for p in opt.muon:
            group_of[p] = "muon"
        for p in opt.adam_params:
            group_of[p] = "adam"
        works = {"muon": [], "head": [], "adam": []}

        if use_ddp and world > 1:
            def _reduce_hook(p):
                works[group_of[p]].append(dist.all_reduce(p.grad, op=dist.ReduceOp.AVG, async_op=True))
            for p in group_of:
                p.register_post_accumulate_grad_hook(_reduce_hook)

        def wait(group):
            for wk in works[group]:
                wk.wait()
            works[group] = []

        # 10-category role weights LUTs
        orphan_w = float(args.orphan_scale) if int(args.orphan_damp) else 1.0
        w_dead_lut = torch.tensor(
            [args.w_tool, 0.0, 0.0, args.w_think, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device
        )
        w_ctx_lut = torch.tensor(
            [0.0, args.w_sys, args.w_user, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device
        )
        w_core_lut = torch.tensor(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, args.w_args, args.w_args_copy, args.w_copy_src, args.w_args_copy * orphan_w],
            dtype=torch.float32, device=device,
        )

        # Start Stage 0 loader
        cur_stage = 0
        T_cur, B_cur, _ = stages[cur_stage]
        loader = DU.StageLoader(
            toks, cats_mmap, T_cur, B_cur, rank, world,
            args.seed + 101, ctok.bos_id, ctok.eos_id,
            int(args.work_match_block), epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0, autostart=True,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )

        def fwd_bwd(ids, cu, mx, tgt, cat, val, af: float, num_passes: int, h_drop: float):
            h = model.hidden(ids, cu, mx, num_passes=num_passes)
            if h_drop > 0.0:
                h = F.dropout(h, p=h_drop, training=True)
            cat_i = cat.long()
            w = (w_core_lut[cat_i] + (w_ctx_lut[cat_i] + w_dead_lut[cat_i]) * af) * val.float()
            loss = ChunkedCE.apply(h, model.lm_head.weight, tgt, w, args.ce_chunk, gW)
            if use_ddp and world > 1:
                works["head"].append(dist.all_reduce(gW, op=dist.ReduceOp.AVG, async_op=True))
            loss.backward()
            model.lm_head.weight.grad = gW
            return loss

        # Compile warmup (p=5 and p=1) on CUDA, then restore clean initial weights/opt
        t_c = time.perf_counter()
        if args.compile and device.type == "cuda":
            # Keep warmup snapshot on CPU to save ~1.5 GiB peak HBM during p=5 compile warmup (RECENT_FAILURES N2)
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            for wp in (5, 1):
                ids, cu, mx, _, _, tgt, cat, val = loader.next(device)
                fwd_bwd(ids, cu, mx, tgt, cat, val, af=1.0, num_passes=wp, h_drop=0.0)
                opt.step(0.0, 0.0, wait)
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            model.reset_moe_counts()
            opt.buf = [b.zero_() for b in opt.buf]
            opt.h_mu.zero_()
            opt.h_nu.zero_()
            opt.t = 0
            opt.adam.state.clear()
            for p in model.parameters():
                p.grad = None
            del init_sd
        compile_s = time.perf_counter() - t_c
        peak_mem_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0

        # Compute exact remaining training budget AFTER startup + compile so total wall finishes cleanly inside budget.json
        wall_so_far = time.perf_counter() - t_wall0
        tw = torch.tensor([wall_so_far], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw, src=0)
        wall_so_far = float(tw.item())
        cap_s = (
            float(args.target_train_wall)
            if args.target_train_wall > 0.0
            else (raw_budget_s if math.isfinite(raw_budget_s) else 10500.0)
        )
        max_clock_s = (raw_budget_s - 5.0) if math.isfinite(raw_budget_s) else cap_s
        train_budget_s = min(max_clock_s, max(30.0, cap_s - wall_so_far - reserve_s))

        # Restart fresh Stage 0 loader at epoch 0 step 0 after warmup
        loader.stop()
        loader = DU.StageLoader(
            toks, cats_mmap, T_cur, B_cur, rank, world,
            args.seed + 101, ctok.bos_id, ctok.eos_id,
            int(args.work_match_block), epoch_cache, pack_fn,
            start_ep=0, start_frac=0.0, autostart=True,
            orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
        )

        # Setup Dual-Window Frobenius-Sphere SWA trackers on rank 0 (2D + per-expert 3D MoE spheres)
        sphere_keys = {
            f"layers.{li}.{n}"
            for li, blk in enumerate(model.layers)
            for n, p in blk.named_parameters() if _is_muon_param(n, p)
        } | {"lm_head.weight"}
        swa_broad = FrobeniusSphereSWA(sphere_keys, max_ckpts=args.swa_max_ckpts) if (int(args.use_swa) and rank == 0) else None
        swa_tail = FrobeniusSphereSWA(sphere_keys, max_ckpts=args.swa_tail_max_ckpts) if (int(args.use_swa) and rank == 0) else None
        swa_broad_grid = np.linspace(float(args.swa_start_frac), 0.99, max(2, int(args.swa_max_ckpts))).tolist()
        swa_tail_grid = np.linspace(float(args.swa_tail_start_frac), 0.995, max(2, int(args.swa_tail_max_ckpts))).tolist()
        swa_broad_i = 0
        swa_tail_i = 0
        gap_grid = [0.25, 0.50, 0.75] if (int(args.gap_probe) and not smoke_mode and holdout_texts and train_probe_texts) else []
        gap_next_i = 0
        gap_log = []

        sig_stop = {"stop": False}
        def _on_sig(signum, frame):
            sig_stop["stop"] = True
        signal.signal(signal.SIGTERM, _on_sig)
        signal.signal(signal.SIGUSR1, _on_sig)

        peak_lr = 0.02 * float(args.lr_mult)
        peak_alr = 0.008 * float(args.lr_mult)
        if rank == 0:
            moe_tag = (
                f"CoreMoE(E={args.moe_num_experts},K={args.moe_top_k},Is={args.moe_shared_inter},Ir={args.moe_expert_inter})"
                if args.moe_enable else "Dense"
            )
            print(
                f"[model] Inkling-VarLoop+{moe_tag} total={pc['total_params']/1e6:.2f}M non_emb={pc['non_embed_params']/1e6:.2f}M "
                f"act(p1/p3)={pc['active_non_embed_p1']/1e6:.1f}M/{pc['active_non_embed_p3']/1e6:.1f}M "
                f"log(p1/p3/p5)={pc['logical_non_embed_passes_1']/1e6:.1f}M/{pc['logical_non_embed_passes_3']/1e6:.1f}M/{pc['logical_non_embed_passes_5']/1e6:.1f}M "
                f"pass_mode={args.pass_mode} wsd={args.wsd_mode}({args.wsd_decay:.2f}) lr_muon={peak_lr:.4f} lr_adam={peak_alr:.4f} "
                f"budget={train_budget_s:.0f}s (raw={raw_budget_s:.0f}s, reserve={reserve_s:.0f}s) compile={compile_s:.1f}s mem={peak_mem_gb:.1f}GB",
                flush=True,
            )

        logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1) if rank == 0 else None
        step = 0
        stage_steps = 0
        tokens_seen = 0
        pass_hist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0}
        t_train0 = time.perf_counter()
        t_log = t_train0
        ema_loss = None
        moe_bal = {"max_ratio": 1.0, "min_ratio": 1.0}
        stable_end_frac = max(0.0, 1.0 - float(args.wsd_decay))

        while True:
            elapsed_train = time.perf_counter() - t_train0
            t_sync = torch.tensor([elapsed_train, 1.0 if sig_stop["stop"] else 0.0], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(t_sync, src=0)
            elapsed_train = float(t_sync[0].item())
            got_sig = float(t_sync[1].item()) > 0.5

            if got_sig or (args.max_steps > 0 and step >= args.max_steps) or (args.max_steps == 0 and elapsed_train >= train_budget_s):
                break

            t_frac = (step / float(max(1, args.max_steps))) if args.max_steps > 0 else min(1.0, elapsed_train / max(1.0, train_budget_s))

            # Progressive Stage transition (16K*2 -> 32K*1: constant N=32768/GPU!)
            if cur_stage + 1 < len(stages) and t_frac >= stages[cur_stage][2]:
                cur_ep, ep_frac = loader.cursor_state(stage_steps)
                loader.stop()
                cur_stage += 1
                T_cur, B_cur, _ = stages[cur_stage]
                stage_steps = 0
                if (T_cur, cur_ep) not in epoch_cache:
                    epoch_cache[(T_cur, cur_ep)] = pack_fn(T_cur, cur_ep)
                loader = DU.StageLoader(
                    toks, cats_mmap, T_cur, B_cur, rank, world,
                    args.seed + 101 + cur_stage * 17, ctok.bos_id, ctok.eos_id,
                    int(args.work_match_block), epoch_cache, pack_fn,
                    start_ep=cur_ep, start_frac=ep_frac, autostart=True,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                if rank == 0:
                    print(f"[stage] step={step} t_frac={t_frac:.3f} -> stage={cur_stage} T={T_cur} B={B_cur}", flush=True)

            # Two-Phase Quality Annealing at cooldown onset (res0_rel: 0.85 -> 0.35)
            if (not qa_swapped) and resampler_cd is not None and t_frac >= stable_end_frac:
                qa_swapped = True
                cur_ep, _ = loader.cursor_state(stage_steps)
                loader.stop()
                active_resampler[0] = resampler_cd
                epoch_cache.clear()
                next_ep = cur_ep + 1
                epoch_cache[(T_cur, next_ep)] = pack_fn(T_cur, next_ep)
                stage_steps = 0
                loader = DU.StageLoader(
                    toks, cats_mmap, T_cur, B_cur, rank, world,
                    args.seed + 303 + next_ep, ctok.bos_id, ctok.eos_id,
                    int(args.work_match_block), epoch_cache, pack_fn,
                    start_ep=next_ep, start_frac=0.0, autostart=True,
                    orphan_damp=bool(args.orphan_damp), orphan_prefix=int(args.orphan_prefix),
                )
                if rank == 0:
                    print(
                        f"[qa_anneal] step={step} t_frac={t_frac:.3f} res0_rel={args.res0_rel:.2f}->{args.res0_rel_cd:.2f} ep={next_ep}",
                        flush=True,
                    )

            step += 1
            stage_steps += 1
            lr_m, af, cd_prog = clock_wsd_schedule(
                step, t_frac, peak_lr, args.warmup_steps, args.wsd_decay,
                args.min_lr_frac, args.anneal_start, anneal_min, wsd_mode=args.wsd_mode,
            )
            lr_a = peak_alr * (lr_m / max(1e-12, peak_lr))
            beta2_cur = 0.98 + (float(args.beta2_cd) - 0.98) * cd_prog
            h_drop = float(args.head_drop) * max(0.0, 1.0 - t_frac)
            num_passes = M.sample_num_passes(
                args.seed, step - 1, mode=args.pass_mode, t_frac=t_frac, switch_frac=float(args.pass_switch_frac)
            )
            pass_hist[num_passes] += 1

            ids, cu, mx, _, _, tgt, cat, val = loader.next(device)
            clock.start()
            loss = fwd_bwd(ids, cu, mx, tgt, cat, val, af=af, num_passes=num_passes, h_drop=h_drop)
            opt_stats = opt.step(lr_m, lr_a, wait, beta2_cur=beta2_cur)
            if args.moe_enable:
                # Freeze load_bias once SWA starts so averaged weights & router biases stay 100% consistent
                if t_frac < float(args.swa_start_frac):
                    b_prog = min(1.0, t_frac / max(1e-6, float(args.swa_start_frac)))
                    gamma_b = float(args.moe_bias_lr) + (float(args.moe_bias_lr_min) - float(args.moe_bias_lr)) * b_prog
                else:
                    gamma_b = 0.0
                moe_bal = model.update_moe_load_bias(gamma_b, use_ddp=use_ddp)
            clock_go = clock.stop()
            tokens_seen += B_cur * T_cur

            if swa_broad is not None and swa_broad_i < len(swa_broad_grid) and t_frac >= swa_broad_grid[swa_broad_i]:
                swa_broad.add(model)
                swa_broad_i += 1
            if swa_tail is not None and swa_tail_i < len(swa_tail_grid) and t_frac >= swa_tail_grid[swa_tail_i]:
                swa_tail.add(model)
                swa_tail_i += 1

            if gap_next_i < len(gap_grid) and t_frac >= gap_grid[gap_next_i]:
                M.set_compiled_blocks(False)
                model.eval()
                eval_p3 = {"passes": [int(args.loop_num_passes)], "weights": [1.0], "temps": [1.0]}
                tr_bpb, _, _, _ = CS.eval_holdout_stack(
                    model, ctok, train_probe_texts[:8], T_final, device, rank, world, use_ddp, eval_plan=eval_p3
                )
                va_bpb, _, _, _ = CS.eval_holdout_stack(
                    model, ctok, holdout_texts[:8], T_final, device, rank, world, use_ddp, eval_plan=eval_p3
                )
                model.train()
                M.set_compiled_blocks(True)
                gap_rec = {
                    "t_frac": round(t_frac, 3), "step": step, "toks_M": round(tokens_seen / 1e6, 2),
                    "train_res1_bpb": round(tr_bpb, 5), "val_res1_bpb": round(va_bpb, 5),
                    "gap": round(va_bpb - tr_bpb, 5),
                }
                gap_log.append(gap_rec)
                if rank == 0:
                    print(
                        f"[gap_probe] tf={t_frac:.2f} step={step} toks={tokens_seen/1e6:.1f}M "
                        f"train_res1={tr_bpb:.5f} val_res1={va_bpb:.5f} gap={va_bpb - tr_bpb:+.5f}",
                        flush=True,
                    )
                gap_next_i += 1

            if step == 1 or step % args.log_every == 0:
                lv = float(loss.detach().item())
                if use_ddp:
                    lt = torch.tensor([lv], dtype=torch.float32, device=device)
                    dist.all_reduce(lt, op=dist.ReduceOp.AVG)
                    lv = float(lt.item())
                ema_loss = lv if ema_loss is None else (0.9 * ema_loss + 0.1 * lv)
                if rank == 0:
                    now = time.perf_counter()
                    dt = max(1e-3, now - t_log)
                    t_log = now
                    rec = {
                        "step": step, "t_frac": round(t_frac, 4), "wall_s": round(now - t_wall0, 1),
                        "loss": round(lv, 5), "ema_loss": round(ema_loss, 5), "p": num_passes,
                        "lr_m": round(lr_m, 6), "af": round(af, 3), "T": T_cur, "toks_M": round(tokens_seen / 1e6, 2),
                        "gm": round(float(opt_stats["gnorm_muon"]), 3),
                        "gh": round(float(opt_stats["gnorm_head"]), 3),
                        "ga": round(float(opt_stats["gnorm_adam"]), 3),
                        "moe_max": round(float(moe_bal["max_ratio"]), 3),
                        "moe_min": round(float(moe_bal["min_ratio"]), 3),
                    }
                    logf.write(json.dumps(rec) + "\n")
                    moe_s = f" moe={moe_bal['max_ratio']:.2f}/{moe_bal['min_ratio']:.2f}" if args.moe_enable else ""
                    print(
                        f"step={step:4d} tf={t_frac:.3f} p={num_passes} loss={lv:.4f} ema={ema_loss:.4f} "
                        f"lr={lr_m:.5f} T={T_cur} toks={tokens_seen/1e6:.1f}M{moe_s} wall={now-t_wall0:.0f}s",
                        flush=True,
                    )
            if not clock_go:
                break

        if loader is not None:
            loader.stop()
            loader = None
        if logf is not None:
            logf.close()

        # 7. Dual-Window Frobenius-Sphere SWA gating (final vs broad [0.78..1.00] vs tail [0.90..1.00]) + fold SurfaceEmb
        if rank == 0:
            if swa_broad is not None and swa_broad.n >= 1:
                swa_broad.add(model)
            if swa_tail is not None and swa_tail.n >= 1:
                swa_tail.add(model)
            n_swa_sync = [
                int(swa_broad.n if swa_broad is not None else 0),
                int(swa_tail.n if swa_tail is not None else 0),
            ]
        else:
            n_swa_sync = [0, 0]
        if use_ddp:
            dist.broadcast_object_list(n_swa_sync, src=0)
        n_broad, n_tail = n_swa_sync

        M.uncompile_blocks()
        model.eval()
        head_fisher = opt.build_head_fisher_precond(prior_alpha=4.0)

        def _load_bcast_and_fold(sd_rank0, has_surf_key: bool):
            if has_surf_key and model.surf_emb is None:
                model.attach_surface_emb(
                    ctok.pb, tagger.canon_lut, specials=ctok.special_ids, alpha=float(args.surf_emb_alpha)
                )
            if rank == 0 and sd_rank0 is not None:
                model.load_state_dict({k: v.to(device) for k, v in sd_rank0.items()}, strict=True)
            if use_ddp:
                for v in model.state_dict().values():
                    dist.broadcast(v, src=0)
            model.fold_surface_emb()

        swa_info = {"winner": "final", "enabled": False, "n_broad": n_broad, "n_tail": n_tail}
        if (n_broad >= 2 or n_tail >= 2) and holdout_texts:
            final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if rank == 0 else None
            has_surf = bool(int(args.use_surface_emb))
            model.fold_surface_emb()
            bpb_final, _, _, _ = CS.eval_holdout_stack(
                model, ctok, holdout_texts, T_final, device, rank, world, use_ddp
            )
            cands = [("final", bpb_final, final_sd)]
            if n_broad >= 2:
                broad_sd = swa_broad.build_state_dict(device="cpu") if rank == 0 else None
                _load_bcast_and_fold(broad_sd, has_surf)
                bpb_broad, _, _, _ = CS.eval_holdout_stack(
                    model, ctok, holdout_texts, T_final, device, rank, world, use_ddp
                )
                cands.append(("swa_broad", bpb_broad, broad_sd))
            if n_tail >= 2:
                tail_sd = swa_tail.build_state_dict(device="cpu") if rank == 0 else None
                _load_bcast_and_fold(tail_sd, has_surf)
                bpb_tail, _, _, _ = CS.eval_holdout_stack(
                    model, ctok, holdout_texts, T_final, device, rank, world, use_ddp
                )
                cands.append(("swa_tail", bpb_tail, tail_sd))

            winner_name, winner_bpb, winner_sd = min(cands, key=lambda x: x[1])
            if winner_name != cands[-1][0]:
                _load_bcast_and_fold(winner_sd, has_surf)
            swa_info = {
                "winner": winner_name,
                "enabled": bool(winner_name != "final"),
                "n_broad": n_broad,
                "n_tail": n_tail,
                "bpb_final": round(bpb_final, 6),
                "scores": {nm: round(sc, 6) for nm, sc, _ in cands},
                "delta": round(winner_bpb - bpb_final, 6),
            }
            if rank == 0:
                sc_str = " ".join(f"{nm}={sc:.5f}" for nm, sc, _ in cands)
                print(
                    f"[swa_gate] winner={winner_name} {sc_str} delta={winner_bpb - bpb_final:+.5f}",
                    flush=True,
                )
            del cands, final_sd
        else:
            model.fold_surface_emb()

        # Free optimizer state before post-training calibration
        del opt, gW
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # Final t_frac=1.00 memorization-gap probe (train_res1 vs val_res1)
        if int(args.gap_probe) and not smoke_mode and holdout_texts and train_probe_texts:
            eval_p3 = {"passes": [int(args.loop_num_passes)], "weights": [1.0], "temps": [1.0]}
            tr_bpb, _, _, _ = CS.eval_holdout_stack(
                model, ctok, train_probe_texts[:8], T_final, device, rank, world, use_ddp, eval_plan=eval_p3
            )
            va_bpb, _, _, _ = CS.eval_holdout_stack(
                model, ctok, holdout_texts[:8], T_final, device, rank, world, use_ddp, eval_plan=eval_p3
            )
            gap_rec = {
                "t_frac": 1.0, "step": step, "toks_M": round(tokens_seen / 1e6, 2),
                "train_res1_bpb": round(tr_bpb, 5), "val_res1_bpb": round(va_bpb, 5),
                "gap": round(va_bpb - tr_bpb, 5),
            }
            gap_log.append(gap_rec)
            if rank == 0:
                print(
                    f"[gap_probe] tf=1.00 step={step} toks={tokens_seen/1e6:.1f}M "
                    f"train_res1={tr_bpb:.5f} val_res1={va_bpb:.5f} gap={va_bpb - tr_bpb:+.5f}",
                    flush=True,
                )

        # 8. Post-training calibration on strictly unseen --data/train holdout docs
        # 8a. Pass-depth & Free Multi-Depth Self-Ensemble calibration
        if int(args.use_self_ens) and holdout_texts:
            cand_p = (2, 3, 4) if smoke_mode else (2, 3, 4, 5)
            eval_plan, pass_info = CS.calibrate_pass_plan(
                model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                cand_passes=cand_p, smoke_mode=smoke_mode,
            )
        else:
            eval_plan = {"passes": [int(args.loop_num_passes)], "weights": [1.0], "temps": [1.0]}
            pass_info = {"selected": f"fixed_p{args.loop_num_passes}", "eval_plan": eval_plan}

        # 8b. SessionPointerV3.1 (Multi-Token `cat -n` Gutter Jump) + strict `[pointer_gate]`
        pointer = None
        ptr_info = {"enabled": False}
        if int(args.use_pointer) and holdout_texts:
            import fit_pointer as FP
            p_iters = 8 if smoke_mode else int(args.ptr_iters)
            cand_ptr = FP.fit(
                model, ctok, toks, cats_mmap, offs, tagger, rank, world, args.seed,
                holdout_docs, args.out, n_iters=p_iters, fit_docs=ptr_fit_docs, eval_plan=eval_plan,
            )
            bpb_noptr, _, _, _ = CS.eval_holdout_stack(
                model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                eval_plan=eval_plan, pointer=None,
            )
            bpb_wptr, _, _, _ = CS.eval_holdout_stack(
                model, ctok, holdout_texts, T_final, device, rank, world, use_ddp,
                eval_plan=eval_plan, pointer=cand_ptr,
            )
            keep_ptr = (bpb_wptr < bpb_noptr - 0.00015)
            if keep_ptr:
                pointer = cand_ptr
            else:
                if rank == 0:
                    pp = os.path.join(args.out, "pointer.pt")
                    if os.path.exists(pp):
                        os.unlink(pp)
            ptr_info = {
                "enabled": bool(keep_ptr),
                "bpb_noptr": round(bpb_noptr, 6), "bpb_wptr": round(bpb_wptr, 6),
                "delta": round(bpb_wptr - bpb_noptr, 6),
            }
            if rank == 0:
                print(
                    f"[pointer_gate] keep={keep_ptr} noptr={bpb_noptr:.5f} wptr={bpb_wptr:.5f} "
                    f"delta={bpb_wptr - bpb_noptr:+.5f}",
                    flush=True,
                )

        # 8c. Zero-Stale Coda-SwiGLU TTT + 2TS/3TS Spherical Head DynEval calibration
        if int(args.use_tta) and holdout_texts:
            ttt_cfg, dyn_cfg, tta_info = CS.calibrate_deep_ttt(
                model, ctok, holdout_texts, head_fisher, pointer, eval_plan,
                T_final, device, rank, world, use_ddp, smoke_mode=smoke_mode,
            )
        else:
            ttt_cfg = {"enabled": False}
            dyn_cfg = {"enabled": False, "lr_head": 0.0}
            tta_info = {"selected": "off"}

        # 8d. Rival-Margin RenderCopyV2+user calibration (384-step early-stop)
        rc_net = None
        rc_info = {"enabled": False}
        if int(args.use_rendercopy) and holdout_texts:
            rc_net, rc_info = CS.fit_and_eval_rendercopy(
                model, ctok, toks, offs, holdout_docs, holdout_texts,
                eval_plan, ttt_cfg, dyn_cfg, head_fisher, pointer,
                T_final, device, rank, world, use_ddp, args.seed, args.out,
                smoke_mode=smoke_mode, fit_docs=ptr_fit_docs,
            )

        # 9. Final end-to-end strict causality & statelessness verification + save artifacts
        final_causal, final_stateless = 0.0, 0.0
        if rank == 0:
            if holdout_texts:
                w_final = M._M(
                    model, ctok, device, T_final, eval_plan=eval_plan,
                    dyn_cfg=dyn_cfg, head_fisher=head_fisher, ttt_cfg=ttt_cfg,
                    pointer=pointer, rendercopy_net=rc_net,
                )
                final_causal, final_stateless = CS.verify_causal_and_stateless(w_final, holdout_texts[0])
                if final_causal > 5e-4 or final_stateless > 1e-5:
                    print(
                        f"[SAFETY] disabling TTA due to causal={final_causal:.2e} stateless={final_stateless:.2e}",
                        flush=True,
                    )
                    ttt_cfg = {"enabled": False}
                    dyn_cfg = {"enabled": False, "lr_head": 0.0}

            torch.save(
                {
                    k: (v.detach().float().cpu() if k.endswith(".load_bias") else v.detach().to(torch.bfloat16).cpu())
                    for k, v in model.state_dict().items()
                },
                os.path.join(args.out, "model.pt"),
            )
            if int(args.use_tta):
                torch.save(head_fisher.detach().float().cpu(), os.path.join(args.out, "head_fisher.pt"))
            if pointer is not None:
                torch.save(pointer.state_dict(), os.path.join(args.out, "pointer.pt"))
            if rc_net is not None:
                torch.save(rc_net.state_dict(), os.path.join(args.out, "rendercopy.pt"))

            cfg_out = dict(
                model=mcfg,
                tokenizer_path=tok_src_path,
                tok_pat=args.tok_pat,
                pass_mode=args.pass_mode,
                eval_plan=eval_plan,
                deep_ttt=ttt_cfg,
                dyn_eval=dyn_cfg,
                use_pointer=(pointer is not None),
                use_rendercopy=(rc_net is not None),
                train_steps=step,
                tokens_seen=tokens_seen,
                pass_hist=pass_hist,
                sel_stats=sel_stats,
                gap_log=gap_log,
                swa_info=swa_info,
                pass_info=pass_info,
                ptr_info=ptr_info,
                tta_info=tta_info,
                rc_info=rc_info,
                final_causal_diff=final_causal,
                final_stateless_diff=final_stateless,
                total_wall_s=round(time.perf_counter() - t_wall0, 2),
            )
            with open(os.path.join(args.out, "config.json"), "w", encoding="utf-8") as f:
                json.dump(cfg_out, f, indent=2)
            print(
                f"[done] steps={step} toks={tokens_seen/1e6:.1f}M pass_hist={pass_hist} "
                f"eval_plan={eval_plan} tta={tta_info.get('selected')} ptr={ptr_info.get('enabled')} "
                f"rc={rc_info.get('enabled')} causal={final_causal:.1e} stateless={final_stateless:.1e} "
                f"wall={cfg_out['total_wall_s']:.1f}s",
                flush=True,
            )

        _run_ok = True
    finally:
        if loader is not None:
            loader.stop()
        if device.type == "cuda":
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if _run_ok and use_ddp and dist.is_initialized():
            try:
                dist.barrier()
            except Exception:
                pass
        _cleanup_retok_dir(retok_tmp_dir, rank)
        if use_ddp and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass


if __name__ == "__main__":
    main()
