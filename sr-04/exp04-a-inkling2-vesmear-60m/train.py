"""Group A [A][60m] Inkling-2-VESmear Pure-Trunk Trainer (`sr-04/exp04-a-inkling2-vesmear-60m`, Claims #9816d4b, #2c7fad6).

Zero copy / pointer / copy-mixer / test-time-adaptation modules (`budget.json = {"test_time_adaptation": false}`).
  - Trunk: `Inkling2VESmear` (`D=1024, I=2816, L=12` = 3 prelude + 3x6 looped core + 3 coda = 24 visits,
    `H=16, KV=4, hd=64`, `5:1` SWA-1024 : Full-32K, `<eos>`-isolated 4-tap dynamic short-convs, Softcapped SwiGLU)
    + Pass-Cached `LexMix-VE` (`--use_ve 1`, zero core-loop matmul recompute across passes 2..3)
    + `<eos>`-Isolated Bigram Input `Smear` (`--use_smear 1`, zero-init step-0 identity)
    + Half-Scale Attention Output Radius (`--attn_out_init_scale 0.5`, `-0.04180` BPB with PMI on 2/2 seeds)
    + Directed `+1` Positive-PMI SVD Init (`--pmi_rank -1` -> `D // 4 = 256` inside private `SurfaceEmbedding` slice `0 : D // 2`)
    + Compile-away `SurfaceEmbedding` (`--use_surface_embed 1`, folded in-place into `embed.weight` at save)
    + Training-only detached-head `TF-MTP-{2,3}` (`--mtp_enable 1`, stripped at save).
  - Group D Validated Speedups: `sr-72/d-inkling-attn`, `sr-71/d-inkling-attnres`, `sr-56/inkling-tap-major`,
    `sr-56/inkling-packed-msggate`, `sr-56/packed-source-decode`, `sr-56/span-role-tagger`, `sr-54/bpe-buffer`,
    396-CTA Hopper SM90 `FusedDenseBF16CE`, ZeRO-1 `ShardedInklingMuonH`, Constant-`N_local=32,768` 3-stage
    curriculum (`8Kx4 -> 16Kx2 -> 32Kx1` per GPU, zero `torch.compile` recompiles), and Step-0 `checkpoint_loop` auto-VRAM check.
  - Logging & Selection: 4-point (`25%, 50%, 75%, 100%`) + `@784s` `15m_wall` judge-aligned unseen-repo vs matched seen-train
    `tool_args` AgenticBPB memorization-gap curve + Multi-Candidate Frobenius-sphere SWA (`{final, swa_broad, swa_tail, swa_blend50}`).
"""
import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import math
import sys
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import bpb as NB
from nanotb import clock
from nanotb.score import assistant_spans, model_output_mask, span_bytes, tool_args_spans, tool_call_spans

import cuda_kernels as CK
import data_pipeline as DP
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

# 10-category base weights (`0..8` from ToolArgsTokenTagger + `9` = orphan rotated-prefix copy damped):
#   0: tool_dead, 1: sys, 2: user, 3: think_dead, 4: reply, 5: tc_shell,
#   6: args_synth, 7: args_copy, 8: copy_src, 9: orphan_copy_damped
W_CAT_BASE = (0.04, 0.03, 0.08, 0.42, 0.62, 1.15, 2.85, 2.45, 0.25, 0.85)
W_CAT_COOL = (0.01, 0.01, 0.03, 0.22, 0.40, 1.05, 3.10, 2.65, 0.12, 0.60)


def parse_args():
    ap = argparse.ArgumentParser(description="Group A [A][60m] Inkling-2-VESmear Trainer")
    ap.add_argument("--data", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seed_offset", type=int, default=0)

    # Architecture (`[A][60m]`: `D=1024, I=2816, L=12` = 3+3x6+3 = 24 visits, `H=16, KV=4, hd=64`, `209M` phys / `348M` log)
    ap.add_argument("--target_vocab", type=int, default=32768)
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--inter", type=int, default=2816)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv_heads", type=int, default=4)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--d_rel", type=int, default=16)
    ap.add_argument("--rel_extent", type=int, default=1024)
    ap.add_argument("--sliding_window", type=int, default=1024)
    ap.add_argument("--sconv_kernel", type=int, default=4)
    ap.add_argument("--loop_start", type=int, default=3)
    ap.add_argument("--loop_end", type=int, default=9)
    ap.add_argument("--loop_passes", type=int, default=3)
    ap.add_argument("--loop_gate_rank", type=int, default=32)
    ap.add_argument("--checkpoint_loop", type=str, default="auto", choices=["auto", "true", "false"])

    # Clean Group-A ablation switches (`--use_ve 0 --use_smear 0` = stock Inkling 2 Mini)
    ap.add_argument("--use_ve", type=int, default=1, choices=[0, 1])
    ap.add_argument("--use_smear", type=int, default=1, choices=[0, 1])
    ap.add_argument("--smear_dim", type=int, default=32)
    ap.add_argument("--use_surface_embed", type=int, default=1, choices=[0, 1])
    ap.add_argument("--attn_out_init_scale", type=float, default=0.5)
    ap.add_argument("--pmi_rank", type=int, default=-1)
    ap.add_argument("--pmi_pairs", type=int, default=2097152)
    ap.add_argument("--fball_final_scale", type=float, default=1.0)
    ap.add_argument("--wd_emb_anneal_swa", type=int, default=1, choices=[0, 1])
    ap.add_argument("--mtp_enable", type=int, default=1, choices=[0, 1])
    ap.add_argument("--mtp_weight", type=float, default=0.14)
    ap.add_argument("--conj_beta", type=float, default=0.08)
    ap.add_argument("--swa_enable", type=int, default=1, choices=[0, 1])
    ap.add_argument("--swa_reproject", type=int, default=1, choices=[0, 1])

    # Constant-`N_local=32,768` 3-stage curriculum (`8Kx32 -> 16Kx16 -> 32Kx8` on 8 GPUs)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--s1_frac", type=float, default=0.30)
    ap.add_argument("--s2_frac", type=float, default=0.65)
    ap.add_argument("--curriculum", type=int, default=1, choices=[0, 1])

    # Optimizer & WSD schedule (`embed_wd=0.0` on Frobenius-sphere Hyperball trunk per `@sr-34 #3393412`)
    ap.add_argument("--lr_mult", type=float, default=float(os.environ.get("LR_MULT", "1.0")))
    ap.add_argument("--peak_lr", type=float, default=0.013)
    ap.add_argument("--peak_adam_lr", type=float, default=0.005)
    ap.add_argument("--embed_wd", type=float, default=0.0)
    ap.add_argument("--warmup_steps", type=int, default=50)
    ap.add_argument("--wsd_decay", type=float, default=0.32)
    ap.add_argument("--min_lr_frac", type=float, default=0.02)
    ap.add_argument("--anneal_start", type=float, default=0.65)
    ap.add_argument("--anneal_min", type=float, default=0.0)
    ap.add_argument("--swa_start", type=float, default=0.68)
    ap.add_argument("--swa_tail_start", type=float, default=0.88)
    ap.add_argument("--swa_every", type=int, default=10)

    # Data selection & fast setup (`retok_max_s=180.0` & `pyarrow` metadata scan for 100% `/data/train` coverage)
    ap.add_argument("--tok_fit_docs", type=int, default=2400)
    ap.add_argument("--tok_fit_slice_toks", type=int, default=4096)
    ap.add_argument("--tok_fit_max_mb", type=float, default=56.0)
    ap.add_argument("--tok_fit_tc_frac", type=float, default=0.10)
    ap.add_argument("--retok_max_s", type=float, default=180.0)
    ap.add_argument("--meta_timeout_s", type=float, default=260.0)
    ap.add_argument("--max_docs", type=int, default=0)
    ap.add_argument("--tier_a_frac", type=float, default=0.78)
    ap.add_argument("--repo_alpha", type=float, default=0.45)
    ap.add_argument("--res0_rel", type=float, default=0.55)
    ap.add_argument("--dup_rel", type=float, default=0.35)
    ap.add_argument("--n_shards", type=int, default=8)
    ap.add_argument("--work_match_block", type=int, default=64)
    ap.add_argument("--val_docs", type=int, default=24)
    ap.add_argument("--eval_max_tokens", type=int, default=0)

    # Timing & execution (`target_train_wall=3455.0s` + ~50s eager+Triton 8-GPU dev score => ~3505s <= 3600s [A][60m])
    ap.add_argument("--target_train_wall", type=float, default=3455.0)
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("MAX_STEPS", "0")))
    ap.add_argument("--compile", type=int, default=1, choices=[0, 1])
    ap.add_argument("--ce_chunk", type=int, default=8192)
    ap.add_argument("--log_every", type=int, default=25)
    args = ap.parse_args()
    args.seed = int(args.seed) + int(args.seed_offset)
    return args


def _atomic_torch_save(obj, path: str):
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _atomic_json_save(obj, path: str):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp, path)


class _MTPHorizonHead(torch.nn.Module):
    """Lightweight Teacher-Forced Gated Bilinear Horizon Head (`k=2` or `k=3`, training-only, zero inference cost)."""

    def __init__(self, d: int, n_ctx_toks: int, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.n_ctx = int(n_ctx_toks)
        self.eps = float(eps)
        in_dim = self.d * (1 + self.n_ctx)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_cand = torch.nn.Linear(in_dim, self.d, bias=False)
        self.w_proj = torch.nn.Linear(self.d, self.d, bias=False)
        self.out_ln = torch.nn.Parameter(torch.ones(self.d))

    @torch.no_grad()
    def init_weights(self, gen: torch.Generator):
        self.ln_h.fill_(1.0)
        self.out_ln.fill_(1.0)
        std_in = 0.68 / math.sqrt(self.w_gate.in_features)
        for lin in (self.w_gate, self.w_cand):
            z = torch.empty(lin.weight.shape, dtype=torch.float32)
            torch.nn.init.trunc_normal_(z, mean=0.0, std=std_in, a=-3 * std_in, b=3 * std_in, generator=gen)
            lin.weight.copy_(z.to(lin.weight.device))
        std_out = 0.34 / math.sqrt(self.d)
        zp = torch.empty(self.w_proj.weight.shape, dtype=torch.float32)
        torch.nn.init.trunc_normal_(zp, mean=0.0, std=std_out, a=-3 * std_out, b=3 * std_out, generator=gen)
        self.w_proj.weight.copy_(zp.to(self.w_proj.weight.device))

    def forward(self, h_sel: torch.Tensor, *e_toks: torch.Tensor) -> torch.Tensor:
        dt = h_sel.dtype
        D = self.d
        parts = [F.rms_norm(h_sel.float(), (D,), weight=self.ln_h.float(), eps=self.eps).to(dt)]
        for e in e_toks:
            parts.append(F.rms_norm(e.float(), (D,), eps=self.eps).to(dt))
        cat_in = torch.cat(parts, dim=-1)
        gated = F.silu(F.linear(cat_in, self.w_gate.weight.to(dt))) * F.linear(cat_in, self.w_cand.weight.to(dt))
        out = h_sel + F.linear(gated, self.w_proj.weight.to(dt))
        return F.rms_norm(out.float(), (D,), weight=self.out_ln.float(), eps=self.eps).to(dt)


class ToolCallMTPAdapter(torch.nn.Module):
    """Training-only Detached-Head `<tool_call>` Multi-Horizon Adapter (`k=2, 3`)."""

    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


def clock_wsd_schedule(
    step: int,
    t_frac: float,
    peak_lr: float,
    warmup_steps: int = 35,
    wsd_decay: float = 0.32,
    min_lr_frac: float = 0.02,
    anneal_start: float = 0.65,
    anneal_min: float = 0.0,
):
    """Clock-fraction WSD (`stable_end = 1 - wsd_decay`) with smooth cosine cooldown + aux-loss annealing."""
    warm = min(1.0, float(step) / max(1, warmup_steps))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end or wsd_decay <= 0.0:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = min_lr_frac + 0.5 * (1.0 - min_lr_frac) * (1.0 + math.cos(math.pi * cd_prog))
    ratio = min(warm, wsd_f)
    lr = peak_lr * ratio

    if t_frac <= anneal_start:
        aux_f = 1.0
    else:
        ap = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        aux_f = anneal_min + (1.0 - anneal_min) * (1.0 - ap)
    return lr, ratio, aux_f, cd_prog


def fball_wsd_scale(
    t_frac: float,
    final_scale: float = 1.0,
    warmup_frac: float = 0.02,
    wsd_decay: float = 0.32,
    min_lr_frac: float = 0.02,
) -> float:
    """Exact analytical LR-integral of `clock_wsd_schedule` contracting Frobenius radius `1.0 -> final_scale`."""
    if final_scale >= 0.999999:
        return 1.0
    p = max(0.0, min(1.0, float(t_frac)))
    d = max(0.0, min(0.95, float(wsd_decay)))
    s = max(0.0, 1.0 - d)
    w = max(0.0, min(s, float(warmup_frac)))
    m = max(0.0, min(1.0, float(min_lr_frac)))
    tot_area = 0.5 * w + (s - w) + 0.5 * (1.0 + m) * d
    if tot_area <= 1e-9:
        return float(final_scale)
    if p <= w and w > 0.0:
        cur_area = 0.5 * (p * p) / w
    elif p <= s or d <= 1e-9:
        cur_area = 0.5 * w + (p - w)
    else:
        u = min(1.0, max(0.0, (p - s) / d))
        cd_int = 0.5 * (1.0 + m) * u + 0.5 * (1.0 - m) * math.sin(math.pi * u) / math.pi
        cur_area = 0.5 * w + (s - w) + d * cd_int
    frac = max(0.0, min(1.0, cur_area / tot_area))
    return 1.0 - (1.0 - float(final_scale)) * frac


def auto_check_checkpoint_loop(
    model: M.Inkling2VESmear,
    mtp_mod: ToolCallMTPAdapter | None,
    opt: OZ.ShardedInklingMuonH,
    ce_ws: CK.DenseBF16CEWorkspace,
    mtp_ce_ws: CK.DenseBF16CEWorkspace | None,
    N_local: int,
    eos_id: int,
    device: torch.device,
    rank: int,
    use_ddp: bool,
    vram_cap_gb: float = 52.0,
) -> bool:
    """Step-0 synthetic worst-case `1 x N_local` VRAM check (post-compile) to safely set `checkpoint_loop` on 80GB H100."""
    if device.type != "cuda":
        model.c["checkpoint_loop"] = False
        return False
    orig_ckpt = bool(model.c.get("checkpoint_loop", True))
    model.c["checkpoint_loop"] = False

    def _probe() -> tuple[int, float]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        V = model.c["vocab"]
        ids = torch.randint(0, max(1, V - 16), (N_local,), dtype=torch.long, device=device)
        cu = torch.tensor([0, N_local], dtype=torch.int32, device=device)
        tgt = torch.randint(0, max(1, V - 16), (N_local,), dtype=torch.long, device=device)
        w = torch.ones((N_local,), dtype=torch.float32, device=device)
        a = torch.ones((N_local,), dtype=torch.float32, device=device)
        w_sum = w.sum()
        opt.zero_grads()
        h = model.hidden(ids, cu, N_local)
        W_act = opt.head_act[:V].detach()
        loss = CK.FusedDenseBF16CE.apply(
            h, W_act, tgt, w, a, w_sum, None, 1.0, ce_ws,
            None, None, None, None, 0.0, True,
        )
        if mtp_mod is not None and mtp_ce_ws is not None and N_local >= 64:
            k_m = min(2048, N_local - 3)
            e1 = model.embed_tokens_raw(ids[1:1 + k_m]).detach().to(h.dtype)
            e2 = model.embed_tokens_raw(ids[2:2 + k_m]).detach().to(h.dtype)
            h2 = mtp_mod.head2(h[:k_m], e1)
            h3 = mtp_mod.head3(h[:k_m], e1, e2)
            wm = w[:k_m]
            w_ms = wm.sum()
            l2 = CK.FusedDenseBF16CE.apply(
                h2, W_act, tgt[:k_m], wm, a[:k_m], w_ms, None, 1.0, mtp_ce_ws,
                None, None, None, None, 0.0, False,
            )
            l3 = CK.FusedDenseBF16CE.apply(
                h3, W_act, tgt[:k_m], wm, a[:k_m], w_ms, None, 1.0, mtp_ce_ws,
                None, None, None, None, 0.0, False,
            )
            loss = loss + 0.10 * (l2 + 0.5 * l3)
        loss.backward()
        torch.cuda.synchronize(device)
        p_gb = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)
        return (1 if p_gb <= vram_cap_gb else 0), p_gb

    ok_local = 0
    peak_gb = 999.0
    try:
        ok_local, peak_gb = _probe()
    except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
        if "out of memory" in str(exc).lower() or isinstance(exc, torch.cuda.OutOfMemoryError):
            traceback.clear_frames(exc.__traceback__)
            ok_local = 0
        else:
            raise
    finally:
        opt.zero_grads()
        if ce_ws.gW_fp32_pad is not None:
            ce_ws.gW_fp32_pad.zero_()
        gc.collect()
        torch.cuda.empty_cache()

    ok_t = torch.tensor([ok_local], dtype=torch.int32, device=device)
    if use_ddp:
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
    use_ckpt = not bool(ok_t.item())
    model.c["checkpoint_loop"] = use_ckpt
    if rank == 0:
        print(
            f"[vram-check] N={N_local} no-ckpt peak={peak_gb:.2f}GB (cap={vram_cap_gb:.0f}GB) "
            f"-> checkpoint_loop={use_ckpt} (orig={orig_ckpt})",
            flush=True,
        )
    return use_ckpt


def prepare_eval_docs_for_rank(
    doc_indices_local: list[int],
    offs: np.ndarray,
    toks: np.ndarray,
    ctok: M.CopyTikTok,
    eval_L: int,
    rank: int,
    world: int,
    eval_max_tokens: int = 0,
):
    """Precomputes exact `nanotb.score` + `nanotb.bpb.plan` windows, greedily load-balanced across DDP ranks."""
    prepared = []
    loads = [0] * max(1, int(world))
    parts = [[] for _ in range(max(1, int(world)))]
    ordered = sorted(
        [int(d) for d in doc_indices_local],
        key=lambda d: -(int(offs[d, 1]) - int(offs[d, 0])),
    )
    for d in ordered:
        r = int(np.argmin(loads))
        parts[r].append(d)
        loads[r] += max(1, int(offs[d, 1]) - int(offs[d, 0]))
    my_docs = sorted(parts[int(rank)])
    eos_id = int(ctok.eos_id)
    for d_idx in my_docs:
        slo, shi = int(offs[d_idx, 0]), int(offs[d_idx, 1])
        raw_ids = np.asarray(toks[slo:shi], dtype=np.int64)
        if len(raw_ids) > 0 and int(raw_ids[-1]) == eos_id:
            raw_ids = raw_ids[:-1]
        if len(raw_ids) < 4:
            continue
        if eval_max_tokens > 0 and len(raw_ids) > eval_max_tokens:
            full_txt = ctok.decode(raw_ids.tolist())
            asst_hdr = "<|start_header_id|>assistant<|end_header_id|>"
            eot_tag = "<|eot_id|>"
            tc_pos = full_txt.find("<tool_call>")
            hdr_pos = full_txt.rfind(asst_hdr, 0, tc_pos) if tc_pos > 0 else full_txt.find(asst_hdr)
            eot_pos = full_txt.find(eot_tag, max(0, tc_pos if tc_pos > 0 else hdr_pos))
            if hdr_pos >= 0 and eot_pos > hdr_pos:
                sub_txt = "<|begin_of_text|>" + full_txt[hdr_pos : eot_pos + len(eot_tag)]
                sub_ids = ctok.encode(sub_txt)[:eval_max_tokens]
                if len(sub_ids) >= 8:
                    raw_ids = np.asarray(sub_ids, dtype=np.int64)
                else:
                    raw_ids = raw_ids[:eval_max_tokens]
            else:
                raw_ids = raw_ids[:eval_max_tokens]
        ids_list = raw_ids.tolist()
        text = ctok.decode(ids_list)
        if not text:
            continue
        tok_offs = ctok.token_offsets(text)
        if len(tok_offs) != len(ids_list):
            ids_list = ctok.encode(text)
            tok_offs = ctok.token_offsets(text)
        n = len(ids_list)
        if n < 4:
            continue
        tok_offs_arr = np.asarray(tok_offs, dtype=np.int64).reshape(-1, 2)
        asst = assistant_spans(text)
        tcalls = tool_call_spans(text, asst)
        targs = tool_args_spans(text, tcalls)
        ta_mask = np.asarray(model_output_mask(text, tok_offs_arr, targs), dtype=bool)
        all_mask = np.asarray(model_output_mask(text, tok_offs_arr, asst), dtype=bool)
        ta_bytes = float(span_bytes(text, targs))
        all_bytes = float(span_bytes(text, asst))
        if ta_bytes <= 0.0 and all_bytes <= 0.0:
            continue
        wins = NB.plan(n, min(int(eval_L), 32768), bos_id=None, first_id=int(ids_list[0]))
        prepared.append({
            "ids": np.asarray(ids_list, dtype=np.int64),
            "ta_mask": ta_mask,
            "all_mask": all_mask,
            "ta_bytes": ta_bytes,
            "all_bytes": all_bytes,
            "wins": wins,
        })
    return prepared


@torch.no_grad()
def eval_docs_agentic_bpb(
    model: M.Inkling2VESmear,
    head_w: torch.Tensor,
    prepared_rank_docs: list[dict],
    device: torch.device,
    use_ddp: bool,
    ce_chunk: int = 4096,
    num_passes: int | None = None,
):
    """Exact judge-aligned sliding-window `tool_args` & `all_assistant` AgenticBPB across all DDP ranks."""
    was_training = model.training
    model.eval()
    ta_nll = 0.0
    ta_bytes = 0.0
    all_nll = 0.0
    all_bytes = 0.0
    V = int(model.c["vocab"])
    W = head_w[:V]

    for doc in prepared_rank_docs:
        ids_np = doc["ids"]
        ta_m = doc["ta_mask"]
        all_m = doc["all_mask"]
        ta_bytes += doc["ta_bytes"]
        all_bytes += doc["all_bytes"]
        for a, b, s, _prepend_bos in doc["wins"]:
            L_w = b - a
            if L_w <= 1 or s >= b:
                continue
            win_ids = torch.from_numpy(ids_np[a:b]).to(device=device, dtype=torch.long)
            cu = torch.tensor([0, L_w], dtype=torch.int32, device=device)
            with M.eager_blocks():
                h = model.hidden(win_ids, cu, L_w, num_passes=num_passes)
            W_dt = W.to(dtype=h.dtype)

            # Position `p` in `win_ids` (`p = k - a - 1`) predicts `ids_np[k]` for `k in max(a+1, s) .. b-1`
            k_lo = max(a + 1, s)
            p_lo = k_lo - a - 1
            p_hi = b - a - 1
            if p_hi <= p_lo:
                continue
            h_pred = h[p_lo:p_hi]
            tgt = win_ids[p_lo + 1:p_hi + 1]
            ta_sel = torch.from_numpy(ta_m[k_lo:b]).to(device=device)
            all_sel = torch.from_numpy(all_m[k_lo:b]).to(device=device)

            n_pred = h_pred.shape[0]
            for c0 in range(0, n_pred, ce_chunk):
                c1 = min(n_pred, c0 + ce_chunk)
                lg = F.linear(h_pred[c0:c1], W_dt).float()
                nll = torch.logsumexp(lg, dim=-1) - lg.gather(1, tgt[c0:c1, None]).squeeze(1)
                if bool(ta_sel[c0:c1].any()):
                    ta_nll += float(nll[ta_sel[c0:c1]].double().sum().item())
                if bool(all_sel[c0:c1].any()):
                    all_nll += float(nll[all_sel[c0:c1]].double().sum().item())

    if was_training:
        model.train()

    vec = torch.tensor([ta_nll, ta_bytes, all_nll, all_bytes], dtype=torch.float64, device=device)
    if use_ddp:
        dist.all_reduce(vec, op=dist.ReduceOp.SUM)
    t_nll, t_b, a_nll, a_b = [float(x) for x in vec.tolist()]
    ln2 = math.log(2.0)
    ta_bpb = (t_nll / (ln2 * t_b)) if t_b > 0.0 else float("nan")
    all_bpb = (a_nll / (ln2 * a_b)) if a_b > 0.0 else float("nan")
    return {"tool_args_bpb": ta_bpb, "all_bpb": all_bpb, "ta_bytes": t_b}


def _build_visit_windows(c: dict) -> list[int]:
    sw = int(c["sliding_window_size"])
    L = int(c["layers"])
    ls, le, np_loop = int(c["loop_start"]), int(c["loop_end"]), int(c["loop_num_passes"])
    layer_w = [-1 if (i % 6 == 5) else sw for i in range(L)]
    return layer_w[:ls] + (layer_w[ls:le] * np_loop) + layer_w[le:]


def _run_main():
    t_wall0 = time.perf_counter()
    t_start_epoch = time.time()
    args = parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    use_ddp = world > 1

    tmp_retok_dir = None
    meta_scanner = None
    active_loader = None
    next_loader = None

    try:
        # 1. Pre-CUDA rank-0 forked setup (BPE fit + batch-4 retokenize + 9-cat pretag)
        (
            _tok_src_path, _src_toks, _src_offs, _src_dec, ctok, tagger,
            toks, cats_mmap, offs, _doc_indices, prompt_hashes, sess_hashes,
            repo_fb_list, meta_scanner, tmp_retok_dir, ready_info,
        ) = DP.run_pre_cuda_fused_setup(args, rank, world, t_start_epoch)

        # 2. Initialize CUDA + DDP AFTER pre-CUDA fork completes
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
        else:
            device = torch.device("cpu")

        if use_ddp:
            backend = "nccl" if device.type == "cuda" else "gloo"
            dist.init_process_group(backend=backend, rank=rank, world_size=world)

        # 3. Resolve streaming metadata (keep background scanner alive across JIT warmup if still running!)
        meta_cur = None
        meta_pending = False
        if rank == 0:
            if meta_scanner is not None:
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=1.5, force_kill=False)
                if raw_meta is not None and len(_doc_indices) == len(offs):
                    res_full, repos_full, insts_full = raw_meta
                    res_sub = res_full[_doc_indices]
                    repos_sub = [repos_full[int(x)] or repo_fb_list[k] for k, x in enumerate(_doc_indices)]
                    insts_sub = [insts_full[int(x)] for x in _doc_indices]
                    meta_cur = (res_sub, repos_sub, insts_sub)
                    meta_scanner.close()
                    meta_scanner = None
                    print(f"[meta] joined scanner early in {meta_s:.2f}s (docs={len(offs)})", flush=True)
                elif meta_err == "running":
                    meta_pending = True
                    meta_cur = (
                        np.full(len(offs), -1, dtype=np.int8),
                        list(repo_fb_list),
                        [""] * len(offs),
                    )
                    print(f"[meta] scanner still running at {meta_s:.2f}s; overlapping with model+JIT warmup", flush=True)
                else:
                    meta_scanner.close()
                    meta_scanner = None
                    meta_cur = (
                        np.full(len(offs), -1, dtype=np.int8),
                        list(repo_fb_list),
                        [""] * len(offs),
                    )
                    print(f"[meta] using intrinsic path-repo fallback (scanner={meta_err})", flush=True)
            else:
                meta_cur = (np.full(len(offs), -1, dtype=np.int8), list(repo_fb_list or ([""] * len(offs))), [""] * len(offs))

        if use_ddp:
            obj_list = [meta_cur, meta_pending]
            dist.broadcast_object_list(obj_list, src=0)
            meta_cur, meta_pending = obj_list[0], bool(obj_list[1])

        # 4. Unseen singleton-repo holdout + matched seen-train probe + GoldenEpochResampler
        T_final = int(args.seq_len)
        B_final = max(world, (int(args.batch) // world) * world)
        val_docs, train_excl = DP.split_and_guard_holdout_docs(
            offs, meta_cur, prompt_hashes, args.val_docs, args.seed, T_final
        )
        p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
            offs, meta_cur, prompt_hashes, train_excl, T_final,
            one_win_per_sess=True,
            tier_a_frac=args.tier_a_frac,
            repo_alpha=args.repo_alpha,
            res0_rel=args.res0_rel,
            dup_rel=args.dup_rel,
        )
        seen_docs = DP.pick_matched_seen_train_docs(offs, p_inc, train_excl, val_docs, args.seed)
        resampler = DP.GoldenEpochResampler(p_inc, repo_ids, train_excl, args.seed)
        shard_of, n_prompts, eff_shards = DP.assign_shards_from_prompt_hashes(prompt_hashes, args.n_shards, args.seed)

        # 5. Build Inkling2VESmear + SurfaceEmbedding + TF-MTP-{2,3} + ZeRO-1 ShardedInklingMuonH
        V_tok = int(ctok.vocab_size)
        V_model = max(V_tok, ((V_tok + 127) // 128) * 128)
        cfg = M.Inkling2VESmear.default_cfg(
            vocab=V_model,
            hidden=args.hidden,
            inter=args.inter,
            layers=args.layers,
            heads=args.heads,
            kv_heads=args.kv_heads,
            head_dim=args.head_dim,
            d_rel=args.d_rel,
            rel_extent=args.rel_extent,
            sliding_window_size=args.sliding_window,
            sconv_kernel_size=args.sconv_kernel,
            loop_start=args.loop_start,
            loop_end=args.loop_end,
            loop_num_passes=args.loop_passes,
            loop_gate_rank=args.loop_gate_rank,
            n_layers_per_attn_res_block=(3 if (args.loop_start % 3 == 0 and args.loop_end % 3 == 0) else max(1, math.gcd(args.loop_start, args.loop_end))),
            context=max(32768, T_final),
            bos_id=int(ctok.bos_id),
            eos_id=int(ctok.eos_id),
            checkpoint_loop=(args.checkpoint_loop != "false"),
            use_ve=bool(args.use_ve),
            use_smear=bool(args.use_smear),
            smear_dim=int(args.smear_dim),
            use_surface_embed=bool(args.use_surface_embed),
            surface_folded=False,
            attn_out_init_scale=float(args.attn_out_init_scale),
        )
        torch.manual_seed(args.seed)
        model = M.Inkling2VESmear(cfg).to(device)
        model.init_weights(seed=args.seed)

        special_tok_ids = (ctok.bos_id, ctok.eos_id, tagger.sh_id, tagger.eh_id, tagger.eot_id)
        if args.use_surface_embed:
            pb_pad = list(ctok.pb) + [b""] * max(0, V_model - len(ctok.pb))
            canon_pad = np.arange(V_model, dtype=np.int64)
            canon_pad[:len(tagger.canon_lut)] = tagger.canon_lut
            surf_rows = M.build_surface_rows(
                pb_pad[:V_model],
                canon_pad[:V_model],
                specials=special_tok_ids,
            )
            model.set_surface_rows(surf_rows.to(device))

        pmi_stats = None
        eff_pmi_rank = (
            max(1, int(args.hidden) // 4)
            if int(args.pmi_rank) < 0
            else min(int(args.pmi_rank), int(args.hidden) // 2)
        )
        if eff_pmi_rank > 0:
            r_pmi = eff_pmi_rank
            if rank == 0:
                holdout_all = set(int(x) for x in val_docs) | set(int(x) for x in train_excl)
                pmi_pairs_arr = M.sample_directed_pairs_from_corpus(
                    toks, offs, holdout_all, V_tok, int(ctok.eos_id),
                    seed=int(args.seed) + 8301, limit=int(args.pmi_pairs),
                )
                fitted_pmi, pmi_stats = M.compute_pmi_svd_factors(
                    pmi_pairs_arr, V_model, r_pmi, seed=int(args.seed) + 8301, device=device,
                )
                ni, no = M.install_pmi_init(
                    model.embed.weight.data, model.lm_head.weight.data,
                    fitted_pmi, special_ids=special_tok_ids,
                )
                pmi_stats["installed_in"] = int(ni)
                pmi_stats["installed_out"] = int(no)
                del pmi_pairs_arr, fitted_pmi
                print(f"[pmi-init] {pmi_stats}", flush=True)
            if use_ddp:
                dist.broadcast(model.embed.weight.data, src=0)
                dist.broadcast(model.lm_head.weight.data, src=0)

        mtp_mod = None
        if args.mtp_enable:
            mtp_mod = ToolCallMTPAdapter(args.hidden, eps=cfg["eps"]).to(device)
            mtp_mod.init_weights(args.seed)

        if device.type == "cuda":
            ce_ok = CK.verify_dense_bf16_ce(V_model, args.hidden, device)
            if rank == 0:
                print(f"[ce-kernel] verify_dense_bf16_ce={ce_ok} V={V_model} D={args.hidden}", flush=True)

        opt = OZ.ShardedInklingMuonH(
            model,
            extra_module=mtp_mod,
            rank=rank,
            world=world,
            embed_wd=args.embed_wd,
        )
        opt.reset_from_model()

        # Constant-`N_local` 3-stage curriculum (`8Kx4 -> 16Kx2 -> 32Kx1` per GPU on 8xH100)
        if args.curriculum and T_final >= 16384 and (args.max_steps == 0 or args.max_steps >= 12):
            stages = [
                (T_final // 4, B_final * 4, float(args.s1_frac)),
                (T_final // 2, B_final * 2, float(args.s2_frac)),
                (T_final, B_final, 1.01),
            ]
        else:
            stages = [(T_final, B_final, 1.01)]

        N_local = (stages[0][1] // world) * stages[0][0]
        ce_chunk = int(args.ce_chunk) if device.type == "cuda" else min(int(args.ce_chunk), max(256, N_local))
        ce_ws = CK.DenseBF16CEWorkspace(min(ce_chunk, N_local), V_model, args.hidden, device, world=world, alloc_wgrad=True)
        mtp_cap = min(4096, N_local)
        mtp_ce_ws = (
            CK.DenseBF16CEWorkspace(min(ce_chunk, mtp_cap), V_model, args.hidden, device, world=world, alloc_wgrad=False)
            if mtp_mod is not None
            else None
        )

        if args.compile and device.type == "cuda":
            M.compile_blocks()
            opt.warmup_compiled_helpers()

        if args.checkpoint_loop == "auto":
            auto_check_checkpoint_loop(
                model, mtp_mod, opt, ce_ws, mtp_ce_ws, N_local, int(ctok.eos_id), device, rank, use_ddp
            )

        visit_windows = _build_visit_windows(cfg)
        epoch_cache = {}
        cur_stage_idx = 0
        cur_T, cur_B, cur_end_frac = stages[0]

        # Warmup 1 synthetic forward+backward on CUDA so Triton/Inductor JIT happens before clock.start()
        if args.compile and device.type == "cuda":
            t_jit0 = time.perf_counter()

            def _jit_warmup_once() -> None:
                w_ids = torch.randint(0, max(1, V_tok - 16), (N_local,), dtype=torch.long, device=device)
                w_cu = torch.arange(0, N_local + 1, cur_T, dtype=torch.int32, device=device)
                if int(w_cu[-1].item()) != N_local:
                    w_cu = torch.tensor([0, N_local], dtype=torch.int32, device=device)
                w_tgt = torch.randint(0, max(1, V_tok - 16), (N_local,), dtype=torch.long, device=device)
                w_w = torch.ones((N_local,), dtype=torch.float32, device=device)
                w_sum = w_w.sum()
                opt.zero_grads()
                h_w = model.hidden(w_ids, w_cu, int(w_cu[1].item() - w_cu[0].item()))
                l_w = CK.FusedDenseBF16CE.apply(
                    h_w, opt.head_act[:V_model].detach(), w_tgt, w_w, w_w, w_sum, None, 1.0, ce_ws,
                    None, None, None, None, 0.0, True,
                )
                l_w.backward()

            jit_ok = 1
            try:
                _jit_warmup_once()
            except (torch.cuda.OutOfMemoryError, RuntimeError) as exc:
                if "out of memory" in str(exc).lower() or isinstance(exc, torch.cuda.OutOfMemoryError):
                    traceback.clear_frames(exc.__traceback__)
                    jit_ok = 0
                else:
                    raise
            finally:
                opt.zero_grads()
                if ce_ws.gW_fp32_pad is not None:
                    ce_ws.gW_fp32_pad.zero_()
                gc.collect()
                torch.cuda.empty_cache()

            jit_t = torch.tensor([jit_ok], dtype=torch.int32, device=device)
            if use_ddp:
                dist.all_reduce(jit_t, op=dist.ReduceOp.MIN)
            if not bool(jit_t.item()):
                model.c["checkpoint_loop"] = True
                _jit_warmup_once()
                opt.zero_grads()
                if ce_ws.gW_fp32_pad is not None:
                    ce_ws.gW_fp32_pad.zero_()
                gc.collect()
                torch.cuda.empty_cache()

            torch.cuda.synchronize(device)
            if rank == 0:
                print(
                    f"[jit] compiled forward+backward warmup in {time.perf_counter() - t_jit0:.2f}s "
                    f"(checkpoint_loop={model.c['checkpoint_loop']})",
                    flush=True,
                )

        # Join background metadata scanner after JIT warmup (`~66s` gzip scan hidden behind `~96s` retok+JIT = 0.0s stall!)
        if meta_pending:
            meta_up = None
            if rank == 0 and meta_scanner is not None:
                wait_after_jit = 30.0 if (args.compile and device.type == "cuda") else 0.2
                raw_meta, meta_s, meta_err = meta_scanner.try_join(max_wait_s=wait_after_jit, force_kill=True)
                meta_scanner.close()
                meta_scanner = None
                if raw_meta is not None and len(_doc_indices) == len(offs):
                    res_full, repos_full, insts_full = raw_meta
                    res_sub = res_full[_doc_indices]
                    repos_sub = [repos_full[int(x)] or repo_fb_list[k] for k, x in enumerate(_doc_indices)]
                    insts_sub = [insts_full[int(x)] for x in _doc_indices]
                    meta_up = (res_sub, repos_sub, insts_sub)
                    print(f"[meta] joined overlapped scanner after warmup in {meta_s:.2f}s (docs={len(offs)})", flush=True)
                else:
                    print(f"[meta] post-warmup scanner fallback (scanner={meta_err}, elapsed={meta_s:.2f}s)", flush=True)
            if use_ddp:
                obj_up = [meta_up]
                dist.broadcast_object_list(obj_up, src=0)
                meta_up = obj_up[0]
            if meta_up is not None:
                meta_cur = meta_up
                val_docs, train_excl = DP.split_and_guard_holdout_docs(
                    offs, meta_cur, prompt_hashes, args.val_docs, args.seed, T_final, prev_val=val_docs
                )
                p_inc, repo_ids, sel_stats = DP.compute_selection_plan(
                    offs, meta_cur, prompt_hashes, train_excl, T_final,
                    one_win_per_sess=True,
                    tier_a_frac=args.tier_a_frac,
                    repo_alpha=args.repo_alpha,
                    res0_rel=args.res0_rel,
                    dup_rel=args.dup_rel,
                )
                seen_docs = DP.pick_matched_seen_train_docs(offs, p_inc, train_excl, val_docs, args.seed)
                resampler = DP.GoldenEpochResampler(p_inc, repo_ids, train_excl, args.seed)

        def _pack_fn(T_stage: int, ep: int):
            return DP.pack_epoch_sharded_bins(
                offs, T_stage, shard_of, eff_shards, resampler, sess_hashes,
                one_win_per_sess=True, ctx_warmup=min(8192, T_stage // 4),
                epoch=ep, layer_windows=visit_windows,
            )

        # Precompute judge-aligned unseen & seen eval windows per rank before starting clock
        val_rank_docs = prepare_eval_docs_for_rank(
            val_docs, offs, toks, ctok, T_final, rank, world, eval_max_tokens=args.eval_max_tokens
        )
        seen_rank_docs = prepare_eval_docs_for_rank(
            seen_docs, offs, toks, ctok, T_final, rank, world, eval_max_tokens=args.eval_max_tokens
        )

        active_loader = DP.StageLoader(
            toks, cats_mmap, cur_T, cur_B, rank, world, args.seed,
            ctok.bos_id, ctok.eos_id, args.work_match_block, epoch_cache, _pack_fn,
            start_ep=0, start_frac=0.0, autostart=True,
        )

        phi_lut_gpu = torch.full((V_model,), -1, dtype=torch.long, device=device)
        phi_lut_gpu[:len(tagger.phi_arr)] = torch.from_numpy(np.asarray(tagger.phi_arr, dtype=np.int64)).to(device)
        w_base_t = torch.tensor(W_CAT_BASE, dtype=torch.float32, device=device)
        w_cool_t = torch.tensor(W_CAT_COOL, dtype=torch.float32, device=device)

        p_counts = model.param_counts()
        if rank == 0:
            print(
                f"[init] Inkling2VESmear V={V_model}(tok={V_tok}) D={args.hidden} I={args.inter} L={args.layers} "
                f"visits={len(visit_windows)} ve={args.use_ve} smear={args.use_smear} surf={args.use_surface_embed} "
                f"mtp={args.mtp_enable} params={p_counts['total_params']/1e6:.2f}M "
                f"(non_emb={p_counts['non_embed_params']/1e6:.2f}M, logical={p_counts['logical_non_embed_activations']/1e6:.2f}M) "
                f"setup={ready_info} sel={sel_stats} val_docs={len(val_docs)} seen_docs={len(seen_docs)}",
                flush=True,
            )

        if device.type == "cuda":
            torch.cuda.synchronize()
        if use_ddp:
            dist.barrier()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        post_cal_reserve_s = (
            (25.0 if args.target_train_wall >= 1800.0 else 4.0)
            if (args.swa_enable or len(val_docs) > 0)
            else 0.5
        )
        wall_loop_start = time.perf_counter() - t_wall0
        tw_t = torch.tensor([wall_loop_start], dtype=torch.float32, device=device)
        if use_ddp:
            dist.broadcast(tw_t, src=0)
        wall_loop_start = float(tw_t.item())

        if args.target_train_wall > 0.0:
            wall_stop_s = max(wall_loop_start + 15.0, float(args.target_train_wall) - post_cal_reserve_s)
            wall_span_s = max(10.0, wall_stop_s - wall_loop_start)
        else:
            wall_stop_s = float("inf")
            wall_span_s = float("inf")

        clock_stop_s = (
            max(8.0, raw_budget_s - post_cal_reserve_s)
            if math.isfinite(raw_budget_s)
            else float("inf")
        )

        if rank == 0:
            print(
                f"[clock] wall_so_far={wall_loop_start:.2f}s raw_budget={raw_budget_s} "
                f"target_wall={args.target_train_wall:.1f}s wall_stop={wall_stop_s:.1f}s clock_stop={clock_stop_s}",
                flush=True,
            )

        peak_lr = float(args.peak_lr) * float(args.lr_mult)
        peak_adam_lr = float(args.peak_adam_lr) * float(args.lr_mult)
        eos_id = int(ctok.eos_id)

        curve_path = os.path.join(args.out, "train_curve.jsonl")
        mem_curve = []
        milestones_done = set()
        milestone_targets = (0.25, 0.50, 0.75)

        step = 0
        stage_steps = 0
        total_tokens = 0
        avg_dt = 0.25
        last_swa_step = -1
        chosen_variant = "final"

        def _compute_progress(cur_step: int, wall_now_s: float, clock_now_s: float, extra_dt: float = 0.0) -> float:
            if args.max_steps > 0:
                return min(1.0, float(cur_step) / float(max(1, args.max_steps)))
            p = 0.0
            if math.isfinite(wall_span_s):
                p = max(p, ((wall_now_s + extra_dt) - wall_loop_start) / wall_span_s)
            if math.isfinite(clock_stop_s):
                p = max(p, (clock_now_s + extra_dt) / clock_stop_s)
            return max(0.0, min(1.0, p))

        def run_step(
            batch_tuple, lr_cur: float, adam_lr_cur: float, aux_f: float, cd_prog: float,
            fball_cur: float = 1.0, wd_emb_cur: float = 1.0,
        ):
            ids_b, cu_b, tgt_b, cat_b, val_b = batch_tuple
            opt.zero_grads()

            w_lut = torch.lerp(w_base_t, w_cool_t, float(cd_prog))
            cat_long = cat_b.long().clamp(0, len(W_CAT_BASE) - 1)
            w_tok = torch.where(val_b, w_lut[cat_long], torch.zeros_like(w_lut[0]))
            a_mask = (val_b & ((cat_b == 6) | (cat_b == 7) | (cat_b == 9))).float()

            w_sum = w_tok.sum()
            w_work = dist.all_reduce(w_sum, op=dist.ReduceOp.AVG, async_op=True) if use_ddp else None

            h = model.hidden(ids_b, cu_b, cur_T)

            head_works = []
            args_stats = [torch.zeros((), device=device), torch.zeros((), device=device)]
            beta_c = float(args.conj_beta) * float(aux_f)
            conj_tgt = phi_lut_gpu[tgt_b] if beta_c > 1e-4 else None
            W_act = opt.head_act[:V_model].detach()

            loss_main = CK.FusedDenseBF16CE.apply(
                h, W_act, tgt_b, w_tok, a_mask, w_sum, w_work, 1.0,
                ce_ws, opt.g_head_sh, head_works, args_stats,
                conj_tgt, beta_c, True,
            )
            total_loss = loss_main

            mtp_w_eff = float(args.mtp_weight) * float(aux_f)
            if mtp_mod is not None and mtp_ce_ws is not None and mtp_w_eff > 1e-4 and N_local >= 8:
                # Teacher-forced multi-horizon k=2, 3 on `<tool_call>` shell/args tokens (capped at mtp_cap).
                # Collectives MUST run unconditionally on every rank even when a rank's local `sel_idx` is empty!
                tc_cand = val_b[:-3] & val_b[1:-2] & val_b[2:-1] & (cat_b[1:-2] >= 5)
                sel_idx = torch.nonzero(tc_cand, as_tuple=False).squeeze(-1)
                if sel_idx.numel() > mtp_cap:
                    stride_m = max(1, sel_idx.numel() // mtp_cap)
                    sel_idx = sel_idx[::stride_m][:mtp_cap]
                n_sel = int(sel_idx.numel())
                if n_sel > 0:
                    cat2 = cat_b[sel_idx + 2].long().clamp(0, len(W_CAT_BASE) - 1)
                    cat3 = cat_b[sel_idx + 3].long().clamp(0, len(W_CAT_BASE) - 1)
                    w2 = w_lut[cat2]
                    w3 = w_lut[cat3]
                    w2_sum_loc = w2.sum()
                    w3_sum_loc = w3.sum()
                else:
                    cat2 = cat3 = w2 = w3 = None
                    w2_sum_loc = torch.zeros((), dtype=torch.float32, device=device)
                    w3_sum_loc = torch.zeros((), dtype=torch.float32, device=device)
                mtp_counts = torch.stack(
                    [w2_sum_loc, w3_sum_loc, torch.tensor(float(n_sel), dtype=torch.float32, device=device)]
                )
                if use_ddp:
                    dist.all_reduce(mtp_counts, op=dist.ReduceOp.AVG)
                w2_sum_avg = mtp_counts[0].clamp_min(1e-6)
                w3_sum_avg = mtp_counts[1].clamp_min(1e-6)
                if n_sel >= 1 and float(mtp_counts[2].item()) > 0.0:
                    h_sel = h[sel_idx]
                    e1 = model.embed_tokens_raw(ids_b[sel_idx + 1]).detach().to(h.dtype)
                    e2 = model.embed_tokens_raw(ids_b[sel_idx + 2]).detach().to(h.dtype)
                    h2 = mtp_mod.head2(h_sel, e1)
                    tgt2 = ids_b[sel_idx + 2]
                    a2 = ((cat2 == 6) | (cat2 == 7) | (cat2 == 9)).float()
                    loss_m2 = CK.FusedDenseBF16CE.apply(
                        h2, W_act, tgt2, w2, a2, w2_sum_avg, None, 1.0,
                        mtp_ce_ws, None, None, None, None, 0.0, False,
                    )
                    h3 = mtp_mod.head3(h_sel, e1, e2)
                    tgt3 = ids_b[sel_idx + 3]
                    a3 = ((cat3 == 6) | (cat3 == 7) | (cat3 == 9)).float()
                    loss_m3 = CK.FusedDenseBF16CE.apply(
                        h3, W_act, tgt3, w3, a3, w3_sum_avg, None, 1.0,
                        mtp_ce_ws, None, None, None, None, 0.0, False,
                    )
                    total_loss = total_loss + mtp_w_eff * (loss_m2 + 0.5 * loss_m3)

            total_loss.backward()
            gnorms = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=cd_prog, fball_scale=fball_cur, wd_emb_scale=wd_emb_cur,
            )
            return float(loss_main.detach().item()), args_stats, gnorms

        while True:
            t_step0 = time.perf_counter()
            wall_now = t_step0 - t_wall0
            el_s = float(clock.total())
            el_t = torch.tensor([wall_now, el_s, avg_dt], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(el_t, src=0)
            wall_now, el_s, avg_dt = float(el_t[0].item()), float(el_t[1].item()), float(el_t[2].item())

            t_frac = _compute_progress(step, wall_now, el_s, extra_dt=0.0)

            # Prefetch next curriculum stage ~15 steps before stage transition
            if cur_stage_idx + 1 < len(stages) and next_loader is None and t_frac >= (cur_end_frac - 0.04):
                nxt_T, nxt_B, _ = stages[cur_stage_idx + 1]
                est_ep, est_fr = active_loader.cursor_state(stage_steps + 12)
                next_loader = DP.StageLoader(
                    toks, cats_mmap, nxt_T, nxt_B, rank, world, args.seed,
                    ctok.bos_id, eos_id, args.work_match_block, epoch_cache, _pack_fn,
                    start_ep=est_ep, start_frac=est_fr, autostart=True,
                )

            if cur_stage_idx + 1 < len(stages) and t_frac >= cur_end_frac:
                est_ep, est_fr = active_loader.cursor_state(stage_steps)
                active_loader.stop()
                cur_stage_idx += 1
                cur_T, cur_B, cur_end_frac = stages[cur_stage_idx]
                stage_steps = 0
                if next_loader is not None:
                    active_loader = next_loader
                    next_loader = None
                else:
                    active_loader = DP.StageLoader(
                        toks, cats_mmap, cur_T, cur_B, rank, world, args.seed,
                        ctok.bos_id, eos_id, args.work_match_block, epoch_cache, _pack_fn,
                        start_ep=est_ep, start_frac=est_fr, autostart=True,
                    )
                if rank == 0:
                    print(
                        f"[stage] step={step} t_frac={t_frac:.3f} -> S{cur_stage_idx+1} T={cur_T} B={cur_B}",
                        flush=True,
                    )

            batch_cur = active_loader.next(device)
            step += 1
            stage_steps += 1
            total_tokens += cur_B * cur_T

            t_frac_sched = _compute_progress(step, wall_now, el_s, extra_dt=avg_dt)
            lr_cur, ratio, aux_f, cd_prog = clock_wsd_schedule(
                step, t_frac_sched, peak_lr,
                warmup_steps=args.warmup_steps,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
                anneal_start=args.anneal_start,
                anneal_min=args.anneal_min,
            )
            adam_lr_cur = peak_adam_lr * ratio
            est_tot_steps = (
                float(max(1, args.max_steps))
                if args.max_steps > 0
                else max(float(step), wall_span_s / max(1e-3, avg_dt) if math.isfinite(wall_span_s) else 2500.0)
            )
            warm_frac_est = min(0.25, float(args.warmup_steps) / max(1.0, est_tot_steps))
            fball_cur = fball_wsd_scale(
                t_frac_sched,
                final_scale=args.fball_final_scale,
                warmup_frac=warm_frac_est,
                wsd_decay=args.wsd_decay,
                min_lr_frac=args.min_lr_frac,
            )
            if args.wd_emb_anneal_swa and t_frac_sched >= args.swa_start:
                wd_emb_cur = max(0.0, 1.0 - (t_frac_sched - args.swa_start) / max(1e-6, 1.0 - args.swa_start))
            else:
                wd_emb_cur = 1.0

            # All weight updates (optimizer step + SWA accumulation) run strictly inside clock.start()..clock.stop()
            clock.start()
            loss_val, a_stats, gnorms = run_step(
                batch_cur, lr_cur, adam_lr_cur, aux_f, cd_prog,
                fball_cur=fball_cur, wd_emb_cur=wd_emb_cur,
            )
            is_last_pred = (
                (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and t_frac_sched >= 0.998)
            )
            if args.swa_enable and last_swa_step != step and (
                (t_frac_sched >= args.swa_start and (step % max(1, args.swa_every) == 0))
                or is_last_pred
            ):
                opt.swa_accumulate(is_tail=(t_frac_sched >= args.swa_tail_start or is_last_pred))
                last_swa_step = step
            go_clock = clock.stop()

            dt_step = time.perf_counter() - t_step0
            avg_dt = 0.90 * avg_dt + 0.10 * dt_step if step > 2 else dt_step

            if rank == 0 and (step == 1 or step % max(1, args.log_every) == 0):
                tok_s = (cur_B * cur_T) / max(1e-4, dt_step)
                gm_v = gnorms["gnorm_muon"]
                gh_v = gnorms["gnorm_head"]
                gm_f = float(gm_v.item() if torch.is_tensor(gm_v) else gm_v)
                gh_f = float(gh_v.item() if torch.is_tensor(gh_v) else gh_v)
                rec = {
                    "step": step,
                    "tokens": total_tokens,
                    "T": cur_T,
                    "B": cur_B,
                    "loss": round(loss_val, 5),
                    "lr": round(lr_cur, 6),
                    "tok_s": round(tok_s, 0),
                    "elapsed_s": round(float(clock.total()), 2),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "gnorm_m": round(gm_f, 3),
                    "gnorm_h": round(gh_f, 3),
                }
                print(
                    f"[train] step={step:4d} S{cur_stage_idx+1}({cur_T}x{cur_B}) tok={total_tokens/1e6:6.1f}M "
                    f"loss={loss_val:.4f} lr={lr_cur:.5f} tok/s={tok_s/1e3:5.1f}K "
                    f"gm={gm_f:.2f} gh={gh_f:.2f} "
                    f"el={rec['elapsed_s']:.1f}s wall={rec['wall_s']:.1f}s",
                    flush=True,
                )
                with open(curve_path, "a", encoding="utf-8") as fc:
                    fc.write(json.dumps(rec) + "\n")

            # 4-point (`25%, 50%, 75%` + `100%` below) seen-vs-unseen memorization-gap logging
            for m_fr in milestone_targets:
                if m_fr not in milestones_done and t_frac_sched >= m_fr and (len(val_docs) > 0 or len(seen_docs) > 0):
                    milestones_done.add(m_fr)
                    t_ev0 = time.perf_counter()
                    ev_val = eval_docs_agentic_bpb(model, opt.head_act, val_rank_docs, device, use_ddp)
                    ev_seen = eval_docs_agentic_bpb(model, opt.head_act, seen_rank_docs, device, use_ddp)
                    gap = ev_val["tool_args_bpb"] - ev_seen["tool_args_bpb"]
                    ev_dt = time.perf_counter() - t_ev0
                    pt = {
                        "milestone": m_fr,
                        "step": step,
                        "tokens": total_tokens,
                        "elapsed_s": round(float(clock.total()), 2),
                        "wall_s": round(time.perf_counter() - t_wall0, 2),
                        "eval_s": round(ev_dt, 2),
                        "unseen_val_bpb": round(ev_val["tool_args_bpb"], 6),
                        "seen_train_bpb": round(ev_seen["tool_args_bpb"], 6),
                        "mem_gap_bpb": round(gap, 6),
                        "unseen_all_bpb": round(ev_val["all_bpb"], 6),
                    }
                    mem_curve.append(pt)
                    if rank == 0:
                        print(
                            f"[mem-gap @{int(m_fr*100):2d}%] step={step} tok={total_tokens/1e6:.1f}M "
                            f"unseen={pt['unseen_val_bpb']:.5f} seen={pt['seen_train_bpb']:.5f} "
                            f"gap={pt['mem_gap_bpb']:+.5f} ({ev_dt:.2f}s)",
                            flush=True,
                        )
                        with open(curve_path, "a", encoding="utf-8") as fc:
                            fc.write(json.dumps({"event": "mem_gap", **pt}) + "\n")

            if (
                "15m_wall" not in milestones_done
                and args.target_train_wall >= 1800.0
                and wall_now >= 784.0
                and (len(val_docs) > 0 or len(seen_docs) > 0)
            ):
                milestones_done.add("15m_wall")
                t_ev15 = time.perf_counter()
                ev_val15 = eval_docs_agentic_bpb(model, opt.head_act, val_rank_docs, device, use_ddp)
                ev_seen15 = eval_docs_agentic_bpb(model, opt.head_act, seen_rank_docs, device, use_ddp)
                gap15 = ev_val15["tool_args_bpb"] - ev_seen15["tool_args_bpb"]
                ev_dt15 = time.perf_counter() - t_ev15
                pt15 = {
                    "milestone": "15m_wall",
                    "step": step,
                    "tokens": total_tokens,
                    "elapsed_s": round(float(clock.total()), 2),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "eval_s": round(ev_dt15, 2),
                    "unseen_val_bpb": round(ev_val15["tool_args_bpb"], 6),
                    "seen_train_bpb": round(ev_seen15["tool_args_bpb"], 6),
                    "mem_gap_bpb": round(gap15, 6),
                    "unseen_all_bpb": round(ev_val15["all_bpb"], 6),
                }
                mem_curve.append(pt15)
                if rank == 0:
                    print(
                        f"[15m_wall @784s] step={step} tok={total_tokens/1e6:.1f}M "
                        f"unseen={pt15['unseen_val_bpb']:.5f} seen={pt15['seen_train_bpb']:.5f} "
                        f"gap={pt15['mem_gap_bpb']:+.5f} ({ev_dt15:.2f}s)",
                        flush=True,
                    )
                    with open(curve_path, "a", encoding="utf-8") as fc:
                        fc.write(json.dumps({"event": "15m_wall", **pt15}) + "\n")

            wall_after = time.perf_counter() - t_wall0
            el_after = float(clock.total())
            stop_t = torch.tensor([wall_after, el_after], dtype=torch.float32, device=device)
            if use_ddp:
                dist.broadcast(stop_t, src=0)
            wall_after, el_after = float(stop_t[0].item()), float(stop_t[1].item())

            should_stop_now = (
                (not go_clock)
                or (args.max_steps > 0 and step >= args.max_steps)
                or (args.max_steps == 0 and (wall_after + avg_dt) >= wall_stop_s)
                or (args.max_steps == 0 and (el_after + avg_dt) >= clock_stop_s)
            )
            if should_stop_now:
                clock.start()
                opt.sync_fp32_to_model()

                ev_raw_val = eval_docs_agentic_bpb(model, model.lm_head.weight, val_rank_docs, device, use_ddp)
                ev_raw_seen = eval_docs_agentic_bpb(model, model.lm_head.weight, seen_rank_docs, device, use_ddp)
                best_val_bpb = ev_raw_val["tool_args_bpb"]
                best_seen_bpb = ev_raw_seen["tool_args_bpb"]
                best_all_bpb = ev_raw_val["all_bpb"]
                chosen_variant = "final"

                if args.swa_enable and opt.swa_n >= 2:
                    reproj = bool(args.swa_reproject)
                    cand_specs = [("swa_broad", False, 0.0), ("swa_blend50", False, 0.5)]
                    if opt.swa_tail_n >= 2:
                        cand_specs.insert(1, ("swa_tail", True, 0.0))
                    cand_logs = [f"final={best_val_bpb:.5f}"]
                    best_spec = None
                    for c_name, use_tail, bf in cand_specs:
                        if opt.swa_apply(reproject_sphere=reproj, use_tail=use_tail, blend_final=bf):
                            ev_c = eval_docs_agentic_bpb(model, model.lm_head.weight, val_rank_docs, device, use_ddp)
                            c_bpb = ev_c["tool_args_bpb"]
                            cand_logs.append(f"{c_name}={c_bpb:.5f}")
                            if not math.isnan(c_bpb) and (math.isnan(best_val_bpb) or c_bpb <= best_val_bpb):
                                best_val_bpb = c_bpb
                                best_all_bpb = ev_c["all_bpb"]
                                chosen_variant = c_name
                                best_spec = (use_tail, bf)
                    if rank == 0:
                        print(
                            f"[swa] broad_n={opt.swa_n} tail_n={opt.swa_tail_n} reproj={args.swa_reproject} "
                            f"{' '.join(cand_logs)} -> {chosen_variant}",
                            flush=True,
                        )
                    if best_spec is not None:
                        opt.swa_apply(reproject_sphere=reproj, use_tail=best_spec[0], blend_final=best_spec[1])
                        ev_best_seen = eval_docs_agentic_bpb(model, model.lm_head.weight, seen_rank_docs, device, use_ddp)
                        best_seen_bpb = ev_best_seen["tool_args_bpb"]
                    else:
                        opt.swa_restore_final()

                # Compile-away SurfaceEmbedding fold: materialize slices directly into `embed.weight`!
                model.fold_surface_rows()
                clock.stop()

                gap_final = best_val_bpb - best_seen_bpb
                pt_final = {
                    "milestone": 1.0,
                    "variant": chosen_variant,
                    "step": step,
                    "tokens": total_tokens,
                    "elapsed_s": round(float(clock.total()), 2),
                    "wall_s": round(time.perf_counter() - t_wall0, 2),
                    "unseen_val_bpb": round(best_val_bpb, 6) if not math.isnan(best_val_bpb) else None,
                    "seen_train_bpb": round(best_seen_bpb, 6) if not math.isnan(best_seen_bpb) else None,
                    "mem_gap_bpb": round(gap_final, 6) if not math.isnan(gap_final) else None,
                    "unseen_all_bpb": round(best_all_bpb, 6) if not math.isnan(best_all_bpb) else None,
                }
                mem_curve.append(pt_final)

                if rank == 0:
                    summary_payload = {
                        "arch": "Inkling2VESmear",
                        "use_ve": int(args.use_ve),
                        "use_smear": int(args.use_smear),
                        "use_surface_embed": int(args.use_surface_embed),
                        "attn_out_init_scale": float(args.attn_out_init_scale),
                        "pmi_rank": int(eff_pmi_rank),
                        "pmi_stats": pmi_stats,
                        "fball_final_scale": float(args.fball_final_scale),
                        "mtp_enable": int(args.mtp_enable),
                        "checkpoint_loop": bool(model.c.get("checkpoint_loop")),
                        "surface_folded": bool(model.c.get("surface_folded")),
                        "chosen_variant": chosen_variant,
                        "swa_snapshots": int(opt.swa_n),
                        "steps": step,
                        "tokens": total_tokens,
                        "clock_seconds": round(float(clock.total()), 2),
                        "wall_seconds": round(time.perf_counter() - t_wall0, 2),
                        "unseen_val_bpb": pt_final["unseen_val_bpb"],
                        "seen_train_bpb": pt_final["seen_train_bpb"],
                        "mem_gap_bpb": pt_final["mem_gap_bpb"],
                        "unseen_all_bpb": pt_final["unseen_all_bpb"],
                        "setup": ready_info,
                        "selection": sel_stats,
                        "mem_curve": mem_curve,
                    }
                    print(
                        f"[finalize @100%] variant={chosen_variant} steps={step} tok={total_tokens/1e6:.1f}M "
                        f"unseen={best_val_bpb:.5f} seen={best_seen_bpb:.5f} gap={gap_final:+.5f} "
                        f"surface_folded={model.c.get('surface_folded')}",
                        flush=True,
                    )
                    _atomic_torch_save(model.state_dict(), os.path.join(args.out, "model.pt"))
                    _atomic_json_save(model.c, os.path.join(args.out, "config.json"))
                    _atomic_json_save(summary_payload, os.path.join(args.out, "mem_curve.json"))
                    _atomic_json_save(summary_payload, os.path.join(args.out, "train_summary.json"))
                break

        if use_ddp:
            dist.barrier()
        if rank == 0:
            print(
                f"[done] steps={step} tokens={total_tokens/1e6:.2f}M variant={chosen_variant} "
                f"total_train_wall={time.perf_counter() - t_wall0:.2f}s",
                flush=True,
            )
    finally:
        if active_loader is not None:
            active_loader.stop()
        if next_loader is not None:
            next_loader.stop()
        if meta_scanner is not None:
            meta_scanner.close()
        DP.cleanup_retok_dir(tmp_retok_dir, rank)
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()


def main():
    _run_main()


if __name__ == "__main__":
    main()

