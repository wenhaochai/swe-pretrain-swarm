"""Main Line v2 baseline submission (`v1_130m`): frozen Inkling 2 Mini 130M recipe with `FRAC` knob.

    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 [--frac 0.1]

Exact frozen Main Line v1 130M recipe packaged as a standard `nanotb.judge --mode speedrun` submission
reading ONLY sandbox mounts (`--data/train`, `--data/train/extra/*`, `--data/tokenizer`):
  - Model: 12-layer Inkling 2 Mini (`hidden=512`, `inter=576`, `heads=8`, `kv_heads=2`, `head_dim=64`,
    `qk_l2_clip=16.0`, `5:1` sliding-1024 : full-32K attention at L3 & L9, `BlockAttnRes` every 3 layers,
    `SmearGate`, `SublayerScale(2.0, 0.5)`, `56,341,505` total / `22,787,073` non-embedding params).
  - Kernels (`data_ref` v2): `inkling_attn_fused` (`SPLIT_FAR=True`, `BIAS_MODE="hyb"`), `inkling_attnres_v2`,
    `inkling_static_sconv`, `inkling_sconv`, `inkling_ckpt`, SM90 396-CTA `FusedDenseBF16CE`.
  - Data & Objective: deterministic `SystemBodyMacro + IsoHomoCopyTikTok` (`V=32,768`, `seed=0`), compile-away
    4-channel `DualSurface` folded on save, 9-category `ToolArgsTokenTagger` role/copy loss weights, context-only
    `HomoConj-CE`, detached `<tool_call>` `TF-MTP-{2,3}`, `head_drop=0.03` annealed after `0.82`.
  - Optimizer & Schedule: ZeRO-1 `ShardedInklingMuonH` (`RowEq-AdamH=0.15`, `emb_wd=0.04`), `B=16`, `T=32,768`
    (`524,288` tok/step, `micro=2`), `lr_mult=0.90`, step-based Linear WSD (`wsd_decay=0.78`, `min_lr_frac=0.015`,
    `mom_cooldown=True`) compressed to `total_steps = stream.n // B` over the first `FRAC` of the 1-epoch all-data
    session order (`perm = np.random.default_rng(seed).permutation(N_sess)`).
"""
from __future__ import annotations

import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
for _d in (_jit_root, f"{_jit_root}/triton", f"{_jit_root}/inductor", f"{_jit_root}/torch_ext"):
    os.makedirs(_d, mode=0o755, exist_ok=True)
    try:
        os.chmod(_d, 0o755)
    except OSError:
        pass
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
import json
import math
import queue
import re
import shutil
import sys
import threading
import time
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

from nanotb import clock
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
try:
    import inkling_step_fused as ISF
except ImportError:
    ISF = None
import lexical as LEX
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=FRAC, help="Fraction of 1-epoch all-data session order (0 < frac <= 1)")
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--inter", type=int, default=576)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--kv_heads", type=int, default=2)
    ap.add_argument("--head_dim", type=int, default=64)
    ap.add_argument("--qk_l2_clip", type=float, default=16.0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=2)
    ap.add_argument("--act_ckpt", type=int, default=0)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    # Modular Group C [V2][130m] MERGE & LOO flags (all default to exact v1_130m semantics)
    ap.add_argument("--variant_name", type=str, default="v2_130m_base_fast")
    ap.add_argument("--d1_res1", type=int, default=0, help="1=D1 resolved==1 extra filter at exact baseline tokens (#5347eed)")
    ap.add_argument("--stage12_hygiene", type=int, default=0)
    ap.add_argument("--win_copy_fix", type=int, default=0)
    ap.add_argument("--d4_wincats", type=int, default=0)
    ap.add_argument("--crop_warm_div", type=int, default=0, help="0=off, 8=T//8 (D5), 12=T//12 (D5b)")
    ap.add_argument("--crop_warm_args_only", type=int, default=1, help="1=D5 (#fa45473), 0=D5b (#6465da3 all cats)")
    ap.add_argument("--doc_pack", type=int, default=0)
    ap.add_argument("--snake_qfix", type=int, default=0, help="1=ISO_SNAKE_QFIX_PAT (#f11bb0c)")
    ap.add_argument("--d8_sysmacro", type=int, default=0, help="1=encode-only SystemBodyMacro across 21 sources (#d6ac16e)")
    ap.add_argument("--homoconj_bpe", type=int, default=0, help="1=HomoConj-CoMerge BPE tc_frac=0.60,conj_frac=0.30,rr_tc=1 (#01109cd)")
    ap.add_argument("--smem_49k", type=int, default=0, help="1=SMEM-CE V=49152 2048-aligned CopyTikTok (#a8580bc)")
    ap.add_argument("--lex_idcore", type=int, default=0, help="1=delimiter-stripped DualSurface (#265e367)")
    ap.add_argument("--lex_punct", type=int, default=0, help="1=PunctLex leading-delimiter + operator DualSurface (nanotb/619)")
    ap.add_argument("--dirpmi_frac", type=float, default=0.0, help="Fraction of hidden dim initialized via Directed +1 PPMI SVD (#d3d3477, 0 disables)")
    ap.add_argument("--forge_rare", type=int, default=0, help="1=MiniMax Forge rare-identifier context floor (#905307c)")
    ap.add_argument("--fold_piece_tau", type=int, default=0, help="1=4-fold unseen-repo OOF FoldedPieceTau-{6,10} (#2ce18e9)")
    ap.add_argument("--wsd_decay", type=float, default=0.78, help="WSD cooldown fraction (0.78 default)")
    ap.add_argument("--wsd_shape", type=str, default="linear", choices=["linear", "1msqrt"], help="WSD cooldown shape ('linear' or O5 '1msqrt')")
    ap.add_argument("--o2_late_cal", type=int, default=0)
    ap.add_argument("--emb_slice_adamh", type=int, default=0, help="1=4-slice DualSurface SliceRowEq-AdamH on embed.weight (#3961812)")
    ap.add_argument("--head_row_eq", type=float, default=0.15, help="DualSurface lm_head private-slice RowEq-AdamH tether (0.15 default, 0.50=#bee1c43)")
    ap.add_argument("--avg_kind", type=str, default="final", choices=["final", "swa_sph05", "ema_slow_sph075"])
    ap.add_argument("--swa_every", type=int, default=6)
    ap.add_argument("--swa_start", type=float, default=0.80)
    ap.add_argument("--ema_start", type=float, default=0.78)
    ap.add_argument("--ema_every", type=int, default=4)
    ap.add_argument("--power_ema_gamma", type=float, default=2.50)
    ap.add_argument("--use_mtp", type=int, default=1)
    ap.add_argument("--beta_conj_peak", type=float, default=0.10)
    ap.add_argument("--head_drop_peak", type=float, default=0.03)
    ap.add_argument("--use_smear", type=int, default=1)
    ap.add_argument("--sublayer_scale", type=int, default=1)
    ap.add_argument("--attn_res_stride", type=int, default=3)
    ap.add_argument("--use_dual_surface", type=int, default=1)
    ap.add_argument("--flat_ce", type=int, default=0)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET['130m'] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
    )
    return ap.parse_args()


def build_model_config(args, ctok: M.CopyTikTok) -> dict:
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)
    L = int(args.layers)
    loop_start = min(3, max(0, L - 1))
    return dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=int(ctok.eos_id),
        eot_id=eot_id,
        layers=L,
        hidden=int(args.hidden),
        inter=int(args.inter),
        heads=int(args.heads),
        kv_heads=int(args.kv_heads),
        head_dim=int(args.head_dim),
        qk_l2_clip_threshold=float(args.qk_l2_clip),
        seq_len=int(args.seq_len),
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=loop_start,
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=int(args.attn_res_stride),
        checkpoint_loop=bool(args.act_ckpt),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=bool(args.use_smear),
        indep_head=True,
        sublayer_scale=bool(args.sublayer_scale),
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


class InklingLoader:
    """Background prefetch loader: Levanter linear window permutation `(a * i + b) % n`, slice `[rank*bl : (rank+1)*bl]`."""

    def __init__(
        self,
        stream: DP.FracInklingStream,
        B: int,
        rank: int,
        world: int,
        data_seed: int,
        start_step: int,
        pin: bool = True,
        micro: int = 0,
        eos_id: int = -1,
    ):
        self.st = stream
        self.n = stream.n
        rng = np.random.default_rng(data_seed)
        if self.n == 1:
            self.a, self.b = 1, 0
        else:
            while True:
                a = int(rng.integers(1, self.n))
                if math.gcd(a, self.n) == 1:
                    break
            self.a, self.b = a, int(rng.integers(0, self.n))
        self.B = int(B)
        self.bl = self.B // int(world)
        self.lo = int(rank) * self.bl
        self.pin = bool(pin)
        self.micro = int(micro)
        self.eos_id = int(eos_id)
        self.q: queue.Queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, args=(int(start_step),), daemon=True)
        self._thr.start()

    def wid(self, i: int) -> int:
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, start_s: int):
        s = start_s
        do_cu = (ISF is not None and self.micro > 0 and self.eos_id >= 0)
        n_m = (self.bl // self.micro) if do_cu else 0
        while not self._stop.is_set():
            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]
            ids_np = np.stack([p[0] for p in pairs])
            cats_np = np.stack([p[1] for p in pairs])
            ids = torch.from_numpy(ids_np)
            cats = torch.from_numpy(cats_np)
            cu_items = None
            if do_cu:
                cu_items = []
                for m_i in range(n_m):
                    cu_np, mx = ISF.cu_seqlens_and_max_np(
                        ids_np[m_i * self.micro : (m_i + 1) * self.micro], self.eos_id
                    )
                    cu_t = torch.from_numpy(cu_np)
                    if self.pin:
                        cu_t = cu_t.pin_memory()
                    cu_items.append((cu_t, mx))
            if self.pin:
                ids = ids.pin_memory()
                cats = cats.pin_memory()
            while not self._stop.is_set():
                try:
                    self.q.put((ids, cats, cu_items), timeout=0.2)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, cats, _ = self.q.get()
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)

    def next_with_cu(self, device: torch.device):
        ids, cats, cu_items = self.q.get()
        cu_gpu = (
            [(cu_t.to(device, non_blocking=self.pin), mx) for cu_t, mx in cu_items]
            if cu_items is not None
            else None
        )
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin), cu_gpu

    def stop(self):
        self._stop.set()


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int = 1, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        in_d = self.d * (1 + int(n_ctx_toks))
        mid = max(256, self.d // 2)
        self.ln_h = torch.nn.Parameter(torch.ones(self.d))
        self.w_gate = torch.nn.Linear(in_d, mid, bias=False)
        self.w_cand = torch.nn.Linear(in_d, mid, bias=False)
        self.w_proj = torch.nn.Linear(mid, self.d, bias=False)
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
        if ISF is not None and torch.is_grad_enabled() and h_sel.is_cuda:
            if len(e_toks) == 1:
                return ISF.run_mtp_head2(self, h_sel, e_toks[0])
            if len(e_toks) == 2:
                return ISF.run_mtp_head3(self, h_sel, e_toks[0], e_toks[1])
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
    def __init__(self, hidden: int, eps: float = 1e-6):
        super().__init__()
        self.head2 = _MTPHorizonHead(hidden, n_ctx_toks=1, eps=eps)
        self.head3 = _MTPHorizonHead(hidden, n_ctx_toks=2, eps=eps)

    @torch.no_grad()
    def init_weights(self, seed: int):
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 3030)
        self.head2.init_weights(gen)
        self.head3.init_weights(gen)


def step_wsd_schedule(
    step_1idx: int,
    total_steps: int,
    peak_lr: float,
    warmup_steps: int,
    wsd_decay: float = 0.78,
    min_lr_frac: float = 0.015,
    anneal_start: float = 0.60,
    anneal_min: float = 0.15,
    mom_cooldown: bool = True,
    o2_late_cal: bool = False,
    wsd_shape: str = "linear",
):
    t_frac = min(1.0, max(0.0, (float(step_1idx) - 0.5) / float(max(1, total_steps))))
    warm = min(1.0, float(step_1idx) / float(max(1, warmup_steps)))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        decay_u = math.sqrt(cd_prog) if wsd_shape == "1msqrt" else cd_prog
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * decay_u)
    lr = peak_lr * min(warm, wsd_f)

    if o2_late_cal:
        o2_start, o2_end = 0.65, 0.90
        if t_frac <= o2_start:
            af = 1.0
        elif t_frac >= o2_end:
            af = float(anneal_min)
        else:
            u = (t_frac - o2_start) / max(1e-6, o2_end - o2_start)
            a_prog = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u))))
            af = 1.0 - (1.0 - float(anneal_min)) * a_prog
    else:
        if t_frac <= anneal_start:
            af = 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
            af = 1.0 - (1.0 - anneal_min) * a_prog
    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return t_frac, lr, af, mom_cd_frac


def compute_aux_schedules(
    t_frac: float,
    has_conj_vocab: bool,
    use_mtp: bool,
    anneal_min: float = 0.15,
    o2_late_cal: bool = False,
    beta_conj_peak: float = 0.10,
    head_drop_peak: float = 0.03,
):
    stage1_end = 0.12
    stage2_end = 0.65
    if o2_late_cal:
        anneal_start = 0.65
        anneal_end = 0.90
        anneal_min_dead = 0.05
        anneal_min_src = 0.08
        if t_frac <= anneal_start:
            af_dead = 1.0
            af_src = 1.0
        elif t_frac >= anneal_end:
            af_dead = anneal_min_dead
            af_src = anneal_min_src
        else:
            u = (t_frac - anneal_start) / max(1e-6, anneal_end - anneal_start)
            a_prog = 0.5 * (1.0 - math.cos(math.pi * min(1.0, max(0.0, u))))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog
    else:
        anneal_start = 0.60
        anneal_min_dead = 0.15
        anneal_min_src = max(0.50, float(anneal_min))
        if t_frac <= anneal_start:
            af_dead = 1.0
            af_src = 1.0
        else:
            a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
            af_dead = 1.0 - (1.0 - anneal_min_dead) * a_prog
            af_src = 1.0 - (1.0 - anneal_min_src) * a_prog

    p_cal = min(1.0, max(0.0, (t_frac - stage2_end) / 0.20))
    w6_cur = (1.0 - p_cal) * 1.24 + p_cal * 1.00
    w7_cur = (1.0 - p_cal) * 0.96 + p_cal * 1.00

    if t_frac >= stage2_end:
        stg12_scale = 0.0
    elif t_frac <= stage1_end:
        stg12_scale = 1.0
    else:
        stg12_scale = 1.0 - (t_frac - stage1_end) / max(1e-6, stage2_end - stage1_end)

    beta_conj = (float(beta_conj_peak) * stg12_scale) if has_conj_vocab else 0.0
    lam2 = (0.12 * stg12_scale) if use_mtp else 0.0
    lam3 = (0.06 * stg12_scale) if use_mtp else 0.0
    head_drop = float(head_drop_peak) * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))
    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop


_CAL_ASST_RE = re.compile(r"<\|start_header_id\|>assistant<\|end_header_id\|>\n?(.*?<\|eot_id\|>)", re.S)
_CAL_THINK_RE = re.compile(r"<think>.*?</think>\n?", re.S)
_CAL_TOOL_RE = re.compile(r"<tool_call>.*?</tool_call>", re.S)
_CAL_ARGS_RE = re.compile(r"<tool_call>\n\{\"name\": \"[^\"]*\", \"arguments\": (.*?)\}\n</tool_call>", re.S)


def _cal_tool_args_spans(text: str) -> list[tuple[int, int]]:
    asst: list[tuple[int, int]] = []
    for m in _CAL_ASST_RE.finditer(text):
        a, b = m.span(1)
        t = _CAL_THINK_RE.match(text, a, b)
        if t:
            a = t.end()
        if b > a:
            asst.append((a, b))
    tc = [t.span() for a, b in asst for t in _CAL_TOOL_RE.finditer(text, a, b)]
    return [m.span(1) for a, b in tc for m in _CAL_ARGS_RE.finditer(text, a, b)]


def _cal_model_output_mask(offsets: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    if not spans or offsets.shape[0] == 0:
        return np.zeros(offsets.shape[0], dtype=bool)
    starts = np.array([a for a, _ in spans], dtype=np.int64)
    ends = np.array([b for _, b in spans], dtype=np.int64)
    last = np.maximum(offsets[:, 1] - 1, offsets[:, 0])
    j = np.searchsorted(starts, last, side="right") - 1
    return (j >= 0) & (last < ends[np.clip(j, 0, None)]) & (offsets[:, 1] > offsets[:, 0])


def _cal_bpb_plan(n: int, L: int, bos_id: int | None, first_id: int) -> list[tuple[int, int, int, bool]]:
    S = max(1, L // 2)
    out: list[tuple[int, int, int, bool]] = []
    lo, prev = 0, 0
    while True:
        hi = min(n, lo + L)
        prepend = (bos_id is not None) and not (lo == 0 and first_id == bos_id)
        out.append((lo, hi, prev, prepend))
        if hi >= n:
            return out
        prev = hi
        lo += S


def _build_piece_class_partitions(ctok: M.CopyTikTok, stream) -> tuple[list[int], list[int]]:
    """Runtime-derived K=6 structural & K=10 <tool_args>-enrichment piece classes from /data/train (0 hardcoded IDs)."""
    V = int(ctok.vocab_size)
    tot_cnt = np.zeros(V, dtype=np.int64)
    arg_cnt = np.zeros(V, dtype=np.int64)
    if stream is not None and len(stream.toks) > 0 and len(stream.cats) > 0:
        n_scan = min(67_108_864, len(stream.toks[0]), len(stream.cats[0]))
        if n_scan > 0:
            seg = np.asarray(stream.toks[0][:n_scan], dtype=np.int64)
            c_seg = np.asarray(stream.cats[0][:n_scan], dtype=np.uint8)
            valid_m = (seg >= 0) & (seg < V)
            if np.any(valid_m):
                tot_cnt = np.bincount(seg[valid_m], minlength=V)
                arg_m = valid_m & ((c_seg == 6) | (c_seg == 7))
                if np.any(arg_m):
                    arg_cnt = np.bincount(seg[arg_m], minlength=V)

    nz = tot_cnt[tot_cnt > 0]
    q30 = float(np.quantile(nz, 0.30)) if len(nz) else 10.0
    q33 = float(np.quantile(nz, 0.33)) if len(nz) else 10.0
    q75 = float(np.quantile(nz, 0.75)) if len(nz) else 100.0
    base_rate = float(arg_cnt.sum()) / max(1.0, float(tot_cnt.sum()))
    arg_enrich = (arg_cnt.astype(np.float64) + 2.0 * base_rate) / (tot_cnt.astype(np.float64) + 2.0)

    special_ids = (
        set(int(x) for x in ctok.special_tokens.values())
        | set(int(x) for x in getattr(ctok, "system_bodies", {}).values())
        | {int(ctok.bos_id), int(ctok.eos_id)}
    )
    cls6 = [0] * V
    cls10 = [0] * V
    for v in range(V):
        b = ctok.pb[v]
        if v in special_ids:
            cls6[v] = 0
            cls10[v] = 0
        elif len(b) <= 1:
            cls6[v] = 1
            cls10[v] = 1
        else:
            has_ws_nl = (b[0] in (9, 10, 13, 32)) or (b"\n" in b)
            is_punct = all((c < 48 or (58 <= c <= 64) or (91 <= c <= 96) or c >= 123) for c in b)
            is_digits = all((48 <= c <= 57) for c in b)
            hi_arg = (base_rate > 1e-6) and (arg_enrich[v] >= 1.25 * base_rate)
            if is_punct:
                cls6[v] = 2
                cls10[v] = 2 if hi_arg else 3
            elif has_ws_nl:
                cls6[v] = 3 if tot_cnt[v] >= q75 else 4
                if is_digits:
                    cls10[v] = 4
                elif tot_cnt[v] >= q75:
                    cls10[v] = 5 if hi_arg else 6
                else:
                    cls10[v] = 7
            else:
                cls6[v] = 5 if tot_cnt[v] < q33 else 4
                if is_digits:
                    cls10[v] = 4
                elif tot_cnt[v] < q30:
                    cls10[v] = 9
                else:
                    cls10[v] = 8
    return cls6, cls10


def _select_unseen_repo_cal_docs(
    data_dir: str,
    tmp_store_dir: str | None,
    seed: int,
    is_cpu_only: bool,
) -> tuple[bool, str, list[tuple[str, int]], dict]:
    """Selects primary /data/train sessions strictly repo-disjoint from want_00.npy and partitions repos into
    4 repo-disjoint OOF fit folds (codes 0..3) + 2 repo-disjoint selection halves (codes 4..5)."""
    if not tmp_store_dir:
        return False, "no_tmp_store_dir", [], {}
    want_path = os.path.join(tmp_store_dir, "want_00.npy")
    offs_path = os.path.join(data_dir, "train", "offsets.npy")
    toks_path = os.path.join(data_dir, "train", "tokens.bin")
    if not (os.path.isfile(want_path) and os.path.isfile(offs_path) and os.path.isfile(toks_path)):
        return False, "missing_primary_store", [], {}

    trained_arr = np.load(want_path)
    trained_idx = set(int(x) for x in trained_arr.tolist())
    offs = np.load(offs_path, mmap_mode="r")
    n_primary = int(offs.shape[0])
    min_unseen = 12 if is_cpu_only else 64
    if n_primary - len(trained_idx) < min_unseen:
        return False, f"insufficient_unseen_sessions({n_primary - len(trained_idx)})", [], {}

    toks = np.memmap(toks_path, dtype=np.uint32, mode="r")
    dec = DP.SourceDecoder(DP.resolve_tokenizer_json(data_dir))
    trained_repos: set[int] = set()
    for i in trained_idx:
        if 0 <= i < n_primary:
            lo, hi = int(offs[i, 0]), int(offs[i, 1])
            if hi > lo:
                head, _, _ = dec.decode_body(toks, lo, min(hi, lo + 2560))
                rh = DP._extract_repo_hash_str(head)
                if rh != 0:
                    trained_repos.add(rh)

    rng = np.random.default_rng(20261204 + int(seed))
    order = rng.permutation(n_primary)
    target_docs = 8 if is_cpu_only else 160
    max_per_repo = 1 if is_cpu_only else 2
    max_src_len = 8500 if is_cpu_only else 1_000_000_000

    raw_docs: list[tuple[str, int]] = []
    repo_cnt: dict[int, int] = {}
    for idx in order:
        i = int(idx)
        if i in trained_idx:
            continue
        lo, hi = int(offs[i, 0]), int(offs[i, 1])
        slen = hi - lo
        if slen < 256 or slen > max_src_len:
            continue
        head, _, _ = dec.decode_body(toks, lo, min(hi, lo + 2560))
        rh = DP._extract_repo_hash_str(head)
        if rh == 0 or rh in trained_repos or repo_cnt.get(rh, 0) >= max_per_repo:
            continue
        body, has_bos, _ = dec.decode_body(toks, lo, hi)
        txt = ("<|begin_of_text|>" + body) if has_bos else body
        if '"arguments": ' not in txt or len(_cal_tool_args_spans(txt)) == 0:
            continue
        repo_cnt[rh] = repo_cnt.get(rh, 0) + 1
        raw_docs.append((txt, rh))
        if len(raw_docs) >= target_docs:
            break

    uniq_repos = list(repo_cnt.keys())
    min_repos = 6 if is_cpu_only else 16
    if len(uniq_repos) < min_repos:
        return False, f"insufficient_unseen_repos({len(uniq_repos)})", [], {}

    rng.shuffle(uniq_repos)
    n_fit_repos = max(4, min(len(uniq_repos) - 2, int(round(0.70 * len(uniq_repos)))))
    repo_to_split: dict[int, int] = {}
    for idx_r, rh in enumerate(uniq_repos[:n_fit_repos]):
        repo_to_split[rh] = idx_r % 4
    for idx_r, rh in enumerate(uniq_repos[n_fit_repos:]):
        repo_to_split[rh] = 4 + (idx_r % 2)

    payload = [(txt, repo_to_split[rh]) for txt, rh in raw_docs]
    payload.sort(key=lambda item: len(item[0]), reverse=True)
    stats = {
        "cal_docs": len(payload),
        "unseen_repos": len(uniq_repos),
        "fit_repos": n_fit_repos,
        "select_repos": len(uniq_repos) - n_fit_repos,
        "trained_repos": len(trained_repos),
    }
    return True, "ok", payload, stats


@torch.no_grad()
def _calibrate_folded_piece_tau(
    folded_sd: dict | None,
    model: M.Inkling2Mini,
    ctok: M.CopyTikTok,
    stream,
    tmp_store_dir: str | None,
    data_dir: str,
    mcfg: dict,
    seed: int,
    rank: int,
    world: int,
    use_ddp: bool,
    device: torch.device,
    t_proc0: float,
    hard_wall_s: float,
) -> dict:
    """Fits 4-fold unseen-repo OOF FoldedPieceTau-{6,10} on cal_fit repos, verifies post-BF16-cast split-half
    gains on disjoint cal_select repos, and folds scale_v into rank-0 folded_sd['lm_head.weight'] in-place."""
    t_cal0 = time.perf_counter()
    is_cpu_only = (device.type == "cpu")
    rem_wall = float(hard_wall_s - (t_cal0 - t_proc0))
    min_rem_s = 10.0 if is_cpu_only else 60.0
    can_run_local = int(rem_wall > min_rem_s)
    go_t = torch.tensor([can_run_local if rank == 0 else 0], dtype=torch.int32, device=device)
    if use_ddp and world > 1:
        dist.broadcast(go_t, src=0)
    if not bool(go_t.item()):
        return {"enabled": False, "reason": "low_remaining_budget"}

    prep_obj = [False, "uninitialized", [], [], [], {}]
    if rank == 0:
        try:
            cls6_list, cls10_list = _build_piece_class_partitions(ctok, stream)
            ok_sel, reason_sel, cal_payload, sel_stats = _select_unseen_repo_cal_docs(
                data_dir=data_dir,
                tmp_store_dir=tmp_store_dir,
                seed=seed,
                is_cpu_only=is_cpu_only,
            )
            prep_obj = [ok_sel, reason_sel, cal_payload, cls6_list, cls10_list, sel_stats]
        except Exception as exc:
            prep_obj = [False, f"prep_err:{type(exc).__name__}", [], [], [], {}]
    if use_ddp and world > 1:
        dist.broadcast_object_list(prep_obj, src=0)

    ok_sel, reason_sel, cal_payload, cls6_list, cls10_list, sel_stats = prep_obj
    if not ok_sel:
        return {"enabled": False, "reason": str(reason_sel)}

    if device.type == "cuda":
        torch.cuda.empty_cache()

    for name, p in model.named_parameters():
        if rank == 0:
            assert folded_sd is not None
            buf = folded_sd[name].to(device=device, dtype=p.dtype).contiguous()
        else:
            buf = torch.empty_like(p, device=device)
        if use_ddp and world > 1:
            dist.broadcast(buf, src=0)
        p.data.copy_(buf)
    model.surface_rows = None
    model.head_surface_rows = None
    model.mark_weights_dirty()
    model.eval()
    W_head_fp32 = model.lm_head.weight.detach().float().clone()
    V, D = int(W_head_fp32.shape[0]), int(W_head_fp32.shape[1])
    act_dt = torch.bfloat16 if device.type == "cuda" else torch.float32

    has_g2_flag = hasattr(M, "G2_EPILOGUE")
    saved_g2 = getattr(M, "G2_EPILOGUE", False)
    saved_fns = (
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MLP_POST_NORMED,
        M._MSG_GATE,
    )
    if has_g2_flag:
        M.G2_EPILOGUE = False
    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    M._MSG_GATE = M._msg_gate_fn
    try:
        tagger = DP.ToolArgsTokenTagger(ctok)
        bos_id = int(ctok.bos_id)
        eos_id = int(ctok.eos_id)
        bos_t = torch.tensor([bos_id], dtype=torch.long, device=device)
        L_win = (min(max(32768, int(mcfg["seq_len"])), 32768) - 1) if device.type == "cuda" else (min(int(mcfg["seq_len"]), 1024) - 1)

        split_stats_loc = torch.zeros((6, 3), dtype=torch.float64, device=device)
        h_fit_chunks: list[torch.Tensor] = []
        y_fit_chunks: list[torch.Tensor] = []
        f_fit_chunks: list[torch.Tensor] = []
        c_fit_chunks: list[torch.Tensor] = []
        h_sel_chunks: list[torch.Tensor] = []
        y_sel_chunks: list[torch.Tensor] = []
        s_sel_chunks: list[torch.Tensor] = []
        c_sel_chunks: list[torch.Tensor] = []

        my_docs = cal_payload[rank::world]
        for txt, split_code in my_docs:
            ids = ctok.encode(txt)
            n_ids = len(ids)
            if n_ids < 2:
                continue
            offs = np.asarray(ctok.token_offsets(txt), dtype=np.int64).reshape(n_ids, 2)
            args_sp = _cal_tool_args_spans(txt)
            if not args_sp:
                continue
            mask_args = _cal_model_output_mask(offs, args_sp)
            if not mask_args.any():
                continue
            doc_bytes = float(sum(len(txt[a:b].encode("utf-8")) for a, b in args_sp))
            if doc_bytes <= 0.0:
                continue
            cats = tagger.tag_session_slice(np.asarray(ids, dtype=np.uint16), 0, n_ids)
            is_cpy = (cats == 7)

            scored_any = False
            syn_cnt_doc = 0
            cpy_cnt_doc = 0
            for lo, hi, s_prev, prepend in _cal_bpb_plan(n_ids, L_win, bos_id, int(ids[0])):
                off = 1 if prepend else 0
                s_eff = max(s_prev, lo + 1 - off)
                if s_eff >= hi or not mask_args[s_eff:hi].any():
                    continue
                seg = torch.as_tensor(ids[lo:hi], dtype=torch.long, device=device)
                x = torch.cat([bos_t, seg], dim=0) if prepend else seg
                cu, mx = M.doc_boundaries(x.unsqueeze(0), eos_id=eos_id)
                h = model.hidden(x, cu, mx)

                rel = np.flatnonzero(mask_args[s_eff:hi])
                tgt_idx = s_eff + rel
                pred_idx = tgt_idx - lo + off - 1
                p_t = torch.as_tensor(pred_idx, dtype=torch.long, device=device)
                h_sub = h.index_select(0, p_t).detach()
                y_sub = torch.as_tensor([ids[int(k)] for k in tgt_idx], dtype=torch.long, device=device)
                c_np = is_cpy[tgt_idx]
                c_sub = torch.as_tensor(c_np, dtype=torch.bool, device=device)
                k_sub = int(len(rel))
                cpy_k = int(c_np.sum())
                syn_cnt_doc += (k_sub - cpy_k)
                cpy_cnt_doc += cpy_k
                scored_any = True

                if split_code < 4:
                    h_fit_chunks.append(h_sub)
                    y_fit_chunks.append(y_sub)
                    f_fit_chunks.append(torch.full((k_sub,), int(split_code), dtype=torch.long, device=device))
                    c_fit_chunks.append(c_sub)
                else:
                    h_sel_chunks.append(h_sub)
                    y_sel_chunks.append(y_sub)
                    s_sel_chunks.append(torch.full((k_sub,), int(split_code - 4), dtype=torch.long, device=device))
                    c_sel_chunks.append(c_sub)

            if scored_any:
                split_stats_loc[split_code, 0] += doc_bytes
                split_stats_loc[split_code, 1] += float(syn_cnt_doc)
                split_stats_loc[split_code, 2] += float(cpy_cnt_doc)
    finally:
        if has_g2_flag:
            M.G2_EPILOGUE = saved_g2
        (
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MLP_POST_NORMED,
            M._MSG_GATE,
        ) = saved_fns

    if use_ddp and world > 1:
        dist.all_reduce(split_stats_loc, op=dist.ReduceOp.SUM)
    split_stats = split_stats_loc.cpu()
    if not bool((split_stats[0:4, 0] > 0.0).all().item() and (split_stats[4:6, 0] > 0.0).all().item()):
        return {"enabled": False, "reason": "empty_fold_or_select_split"}

    if h_fit_chunks:
        h_fit = torch.cat(h_fit_chunks, dim=0)
        y_fit = torch.cat(y_fit_chunks, dim=0)
        f_fit = torch.cat(f_fit_chunks, dim=0)
        c_fit = torch.cat(c_fit_chunks, dim=0)
    else:
        h_fit = torch.empty((0, D), dtype=act_dt, device=device)
        y_fit = torch.empty((0,), dtype=torch.long, device=device)
        f_fit = torch.empty((0,), dtype=torch.long, device=device)
        c_fit = torch.empty((0,), dtype=torch.bool, device=device)
    del h_fit_chunks, y_fit_chunks, f_fit_chunks, c_fit_chunks

    if h_sel_chunks:
        h_sel = torch.cat(h_sel_chunks, dim=0)
        y_sel = torch.cat(y_sel_chunks, dim=0)
        s_sel = torch.cat(s_sel_chunks, dim=0)
        c_sel = torch.cat(c_sel_chunks, dim=0)
    else:
        h_sel = torch.empty((0, D), dtype=act_dt, device=device)
        y_sel = torch.empty((0,), dtype=torch.long, device=device)
        s_sel = torch.empty((0,), dtype=torch.long, device=device)
        c_sel = torch.empty((0,), dtype=torch.bool, device=device)
    del h_sel_chunks, y_sel_chunks, s_sel_chunks, c_sel_chunks

    ln2 = math.log(2.0)
    W_base_cast = W_head_fp32.to(act_dt).contiguous()
    n_fit_loc = int(h_fit.shape[0])
    z_fit = torch.empty((n_fit_loc, V), dtype=torch.float32, device=device)
    for i0 in range(0, n_fit_loc, 4096):
        i1 = min(n_fit_loc, i0 + 4096)
        z_fit[i0:i1] = F.linear(h_fit[i0:i1], W_base_cast).float()
    del h_fit

    t_grid = [0.92, 0.95, 0.97, 0.985, 1.0, 1.015, 1.03, 1.05, 1.08, 1.12]
    idx_one = t_grid.index(1.0)
    sc_nll_loc = torch.zeros(len(t_grid), dtype=torch.float64, device=device)
    if n_fit_loc > 0:
        for ti, t_val in enumerate(t_grid):
            inv_t = 1.0 / t_val
            for i0 in range(0, n_fit_loc, 4096):
                i1 = min(n_fit_loc, i0 + 4096)
                sc_nll_loc[ti] += F.cross_entropy(z_fit[i0:i1] * inv_t, y_fit[i0:i1], reduction="sum").double()
    if use_ddp and world > 1:
        dist.all_reduce(sc_nll_loc, op=dist.ReduceOp.SUM)
    fit_bytes_tot = float(split_stats[0:4, 0].sum().item())
    sc_bpbs = [float(sc_nll_loc[ti].item()) / (fit_bytes_tot * ln2) for ti in range(len(t_grid))]
    fit_bpb_raw = sc_bpbs[idx_one]
    best_ti = int(min(range(len(t_grid)), key=lambda k: sc_bpbs[k]))
    t0_best = float(t_grid[best_ti])
    inv_t0 = (1.0 / t0_best) if (fit_bpb_raw - sc_bpbs[best_ti] > 5e-5 and abs(t0_best - 1.0) > 1e-6) else 1.0

    cls6_gpu = torch.tensor(cls6_list, dtype=torch.long, device=device)
    cls10_gpu = torch.tensor(cls10_list, dtype=torch.long, device=device)

    def _eval_fit_folds(alpha_4k: torch.Tensor, cls_gpu: torch.Tensor) -> torch.Tensor:
        out_f = torch.zeros((4, 3), dtype=torch.float64, device=device)
        if n_fit_loc > 0:
            a_f32 = alpha_4k.to(device=device, dtype=torch.float32)
            for fi in range(4):
                m_va = (f_fit == fi)
                idx = torch.nonzero(m_va, as_tuple=False).squeeze(-1)
                if idx.numel() == 0:
                    continue
                scale_v = a_f32[fi][cls_gpu]
                for j0 in range(0, int(idx.numel()), 4096):
                    sl = idx[j0 : j0 + 4096]
                    lg = z_fit.index_select(0, sl) * scale_v.unsqueeze(0)
                    yy = y_fit.index_select(0, sl)
                    cc = c_fit.index_select(0, sl)
                    nll_v = F.cross_entropy(lg, yy, reduction="none").double()
                    out_f[fi, 0] += nll_v.sum()
                    m_syn = ~cc
                    if m_syn.any():
                        out_f[fi, 1] += nll_v[m_syn].sum()
                    if cc.any():
                        out_f[fi, 2] += nll_v[cc].sum()
        if use_ddp and world > 1:
            dist.all_reduce(out_f, op=dist.ReduceOp.SUM)
        return out_f.cpu()

    def _solve_oof_newton_4fold(lam: float, K_cur: int, cls_gpu: torch.Tensor, n_iter: int = 6) -> torch.Tensor:
        alphas = torch.full((4, K_cur), float(inv_t0), dtype=torch.float64)
        tgt_fold_loc = torch.zeros((4, K_cur), dtype=torch.float64, device=device)
        for fi in range(4):
            idx_f = torch.nonzero(f_fit == fi, as_tuple=False).squeeze(-1) if n_fit_loc > 0 else torch.empty((0,), dtype=torch.long, device=device)
            if idx_f.numel() > 0:
                zf = z_fit.index_select(0, idx_f)
                yf = y_fit.index_select(0, idx_f)
                zy = zf.gather(1, yf.unsqueeze(1)).squeeze(1).double()
                ycls = cls_gpu.index_select(0, yf)
                tgt_fold_loc[fi].scatter_add_(0, ycls, zy)
        if use_ddp and world > 1:
            dist.all_reduce(tgt_fold_loc, op=dist.ReduceOp.SUM)
        tgt_tot = tgt_fold_loc.sum(dim=0)
        tgt_tr = (tgt_tot.unsqueeze(0) - tgt_fold_loc).cpu()

        fit_b_f = split_stats[0:4, 0]
        fit_b_tr = float(fit_b_f.sum().item()) - fit_b_f
        eye_k = torch.eye(K_cur, dtype=torch.float64)

        for _ in range(n_iter):
            pack = torch.zeros((4, K_cur + K_cur * K_cur), dtype=torch.float64, device=device)
            if n_fit_loc > 0:
                a_dev = alphas.to(device=device, dtype=torch.float32)
                for fi in range(4):
                    idx_tr = torch.nonzero(f_fit != fi, as_tuple=False).squeeze(-1)
                    if idx_tr.numel() == 0:
                        continue
                    scale_v = a_dev[fi][cls_gpu]
                    g_sum = torch.zeros(K_cur, dtype=torch.float64, device=device)
                    H_sum = torch.zeros((K_cur, K_cur), dtype=torch.float64, device=device)
                    for j0 in range(0, int(idx_tr.numel()), 2048):
                        sl = idx_tr[j0 : j0 + 2048]
                        nb = int(sl.numel())
                        z_b = z_fit.index_select(0, sl)
                        probs = torch.softmax(z_b * scale_v.unsqueeze(0), dim=-1)
                        pz = probs * z_b
                        m_f = torch.zeros((nb, K_cur), dtype=torch.float32, device=device)
                        m_f.scatter_add_(1, cls_gpu.unsqueeze(0).expand(nb, -1), pz)
                        m_d = m_f.double()
                        pz2_v = (pz * z_b).sum(dim=0).double()
                        s_v = torch.zeros(K_cur, dtype=torch.float64, device=device)
                        s_v.scatter_add_(0, cls_gpu, pz2_v)
                        g_sum += m_d.sum(dim=0)
                        H_sum += torch.diag(s_v) - (m_d.t() @ m_d)
                    pack[fi, :K_cur] = g_sum
                    pack[fi, K_cur:] = H_sum.reshape(-1)
            if use_ddp and world > 1:
                dist.all_reduce(pack, op=dist.ReduceOp.SUM)
            pack_cpu = pack.cpu()
            for fi in range(4):
                inv_d = 1.0 / max(1e-9, float(fit_b_tr[fi].item()) * ln2)
                g_acc = pack_cpu[fi, :K_cur] - tgt_tr[fi]
                H_acc = pack_cpu[fi, K_cur:].reshape(K_cur, K_cur)
                g_J = inv_d * g_acc + lam * (alphas[fi] - float(inv_t0))
                H_J = inv_d * (0.5 * (H_acc + H_acc.t())) + (lam + 1e-6) * eye_k
                evals, evecs = torch.linalg.eigh(H_J)
                step_nr = evecs @ ((evecs.t() @ g_J) / evals.clamp_min(1e-6))
                max_st = float(step_nr.abs().max().item())
                if max_st > 0.20:
                    step_nr = step_nr * (0.20 / max_st)
                alphas[fi] = (alphas[fi] - step_nr).clamp(min=0.72 * float(inv_t0), max=1.38 * float(inv_t0))
        return alphas

    sc_oof_mat = _eval_fit_folds(torch.full((4, 6), float(inv_t0), dtype=torch.float64), cls6_gpu)
    fit_fold_bpb_sc = [float(sc_oof_mat[fi, 0].item()) / (float(split_stats[fi, 0].item()) * ln2) for fi in range(4)]
    oof_bpb_sc = float(sc_oof_mat[:, 0].sum().item()) / (fit_bytes_tot * ln2)
    oof_syn_sc = float(sc_oof_mat[:, 1].sum().item()) / max(1.0, float(split_stats[0:4, 1].sum().item()))
    oof_cpy_sc = float(sc_oof_mat[:, 2].sum().item()) / max(1.0, float(split_stats[0:4, 2].sum().item()))

    candidates: list[tuple[str, float, torch.Tensor, float]] = []
    if abs(inv_t0 - 1.0) > 1e-6:
        candidates.append(("scalar", 0.0, torch.full((V,), float(inv_t0), dtype=torch.float32, device=device), fit_bpb_raw - oof_bpb_sc))

    nr_iters = 2 if is_cpu_only else 6
    lam_grid = (0.02, 0.30) if is_cpu_only else (0.005, 0.02, 0.08, 0.30, 1.00)
    for K_cur, cls_gpu, min_oof_imp in ((6, cls6_gpu, 5e-5), (10, cls10_gpu, 1e-4)):
        for lam in lam_grid:
            alphas_4k = _solve_oof_newton_4fold(lam, K_cur, cls_gpu, n_iter=nr_iters)
            cand_mat = _eval_fit_folds(alphas_4k, cls_gpu)
            cand_bpb = float(cand_mat[:, 0].sum().item()) / (fit_bytes_tot * ln2)
            cand_syn = float(cand_mat[:, 1].sum().item()) / max(1.0, float(split_stats[0:4, 1].sum().item()))
            cand_cpy = float(cand_mat[:, 2].sum().item()) / max(1.0, float(split_stats[0:4, 2].sum().item()))
            fold_wins = sum(
                1
                for fi in range(4)
                if (float(cand_mat[fi, 0].item()) / (float(split_stats[fi, 0].item()) * ln2)) < fit_fold_bpb_sc[fi]
            )
            if (
                cand_bpb < oof_bpb_sc - min_oof_imp
                and fold_wins >= 3
                and cand_syn <= oof_syn_sc + 1e-3
                and cand_cpy <= oof_cpy_sc + 1e-3
            ):
                alpha_bag = alphas_4k.mean(dim=0).to(device=device, dtype=torch.float32)
                candidates.append((f"piece{K_cur}", float(lam), alpha_bag[cls_gpu], oof_bpb_sc - cand_bpb))

    del z_fit

    n_sel_loc = int(h_sel.shape[0])

    def _eval_select_bf16(scale_v_gpu: torch.Tensor | None) -> tuple[float, float, float, float, float]:
        W_eval = W_base_cast if scale_v_gpu is None else (W_head_fp32 * scale_v_gpu.unsqueeze(1)).to(act_dt).contiguous()
        acc = torch.zeros(4, dtype=torch.float64, device=device)
        if n_sel_loc > 0:
            for j0 in range(0, n_sel_loc, 4096):
                j1 = min(n_sel_loc, j0 + 4096)
                lg = F.linear(h_sel[j0:j1], W_eval).float()
                yy = y_sel[j0:j1]
                ss = s_sel[j0:j1]
                cc = c_sel[j0:j1]
                nll_v = F.cross_entropy(lg, yy, reduction="none").double()
                m_ev = (ss == 0)
                if m_ev.any():
                    acc[0] += nll_v[m_ev].sum()
                m_od = (ss == 1)
                if m_od.any():
                    acc[1] += nll_v[m_od].sum()
                m_sy = ~cc
                if m_sy.any():
                    acc[2] += nll_v[m_sy].sum()
                if cc.any():
                    acc[3] += nll_v[cc].sum()
        if use_ddp and world > 1:
            dist.all_reduce(acc, op=dist.ReduceOp.SUM)
        a_cpu = acc.cpu()
        b_ev = float(split_stats[4, 0].item())
        b_od = float(split_stats[5, 0].item())
        b_all = b_ev + b_od
        syn_toks = max(1.0, float((split_stats[4, 1] + split_stats[5, 1]).item()))
        cpy_toks = max(1.0, float((split_stats[4, 2] + split_stats[5, 2]).item()))
        return (
            float((a_cpu[0] + a_cpu[1]).item()) / (b_all * ln2),
            float(a_cpu[0].item()) / (b_ev * ln2),
            float(a_cpu[1].item()) / (b_od * ln2),
            float(a_cpu[2].item()) / syn_toks,
            float(a_cpu[3].item()) / cpy_toks,
        )

    sel_raw_all, sel_raw_ev, sel_raw_od, sel_raw_syn, sel_raw_cpy = _eval_select_bf16(None)
    min_sel_gain = 1e-5 if is_cpu_only else 1.5e-4
    best_sel_bpb = sel_raw_all
    best_cand = None

    for c_name, c_lam, c_scale_v, c_oof_gain in candidates:
        c_all, c_ev, c_od, c_syn, c_cpy = _eval_select_bf16(c_scale_v)
        if (
            c_all < best_sel_bpb
            and (sel_raw_all - c_all) >= min_sel_gain
            and c_ev < sel_raw_ev
            and c_od < sel_raw_od
            and c_syn <= sel_raw_syn + 1e-3
            and c_cpy <= sel_raw_cpy + 1e-3
        ):
            best_sel_bpb = c_all
            best_cand = (c_name, c_lam, c_scale_v.detach().cpu(), c_oof_gain, c_ev, c_od)

    del h_sel, y_sel, s_sel, c_sel, W_head_fp32, W_base_cast
    if device.type == "cuda":
        torch.cuda.empty_cache()

    win_obj = [False, "none", 0.0, 0.0, sel_raw_all, sel_raw_all, None]
    if rank == 0 and best_cand is not None:
        c_name, c_lam, scale_cpu, c_oof_gain, _, _ = best_cand
        win_obj = [True, c_name, c_lam, c_oof_gain, sel_raw_all, best_sel_bpb, scale_cpu]
    if use_ddp and world > 1:
        dist.broadcast_object_list(win_obj, src=0)

    folded, mode_win, lam_win, oof_gain_win, raw_bpb_out, cal_bpb_out, scale_cpu_win = win_obj
    if rank == 0 and folded and folded_sd is not None and scale_cpu_win is not None:
        folded_sd["lm_head.weight"].mul_(scale_cpu_win.to(dtype=folded_sd["lm_head.weight"].dtype).unsqueeze(1))

    cal_s = round(time.perf_counter() - t_cal0, 3)
    info = {
        "enabled": bool(folded),
        "mode": str(mode_win),
        "lam": round(float(lam_win), 4),
        "T0_fit": round(float(t0_best), 4),
        "oof_gain_bpb": round(float(oof_gain_win), 6),
        "select_raw_bpb": round(float(raw_bpb_out), 6),
        "select_cal_bpb": round(float(cal_bpb_out), 6),
        "select_gain_bpb": round(float(raw_bpb_out - cal_bpb_out), 6),
        "candidates_passed_oof": len(candidates),
        "cal_seconds": cal_s,
        **sel_stats,
    }
    if rank == 0:
        print("PIECE_TAU_CAL", json.dumps(info), flush=True)
    return info


def save_submission_checkpoint(
    out_dir: str,
    rank: int,
    world: int,
    opt: OZ.ShardedInklingMuonH,
    mcfg: dict,
    meta_dict: dict,
    avg_kind: str = "final",
    *,
    fold_piece_tau: bool = False,
    model: M.Inkling2Mini | None = None,
    ctok: M.CopyTikTok | None = None,
    stream=None,
    tmp_store_dir: str | None = None,
    data_dir: str | None = None,
    seed: int = 0,
    use_ddp: bool = False,
    device: torch.device | None = None,
    t_proc0: float = 0.0,
    hard_wall_s: float = 1e9,
):
    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + optional FoldedPieceTau + `config.json`)."""
    use_ema_flag = avg_kind in ("ema_slow", "ema_slow_sph075")
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=use_ema_flag, avg_kind=avg_kind)
    if fold_piece_tau and model is not None and ctok is not None and data_dir is not None and device is not None:
        try:
            cal_info = _calibrate_folded_piece_tau(
                folded_sd=folded_sd,
                model=model,
                ctok=ctok,
                stream=stream,
                tmp_store_dir=tmp_store_dir,
                data_dir=data_dir,
                mcfg=mcfg,
                seed=seed,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                device=device,
                t_proc0=t_proc0,
                hard_wall_s=hard_wall_s,
            )
        except Exception as exc:
            cal_info = {"enabled": False, "reason": f"cal_exc:{type(exc).__name__}"}
            if rank == 0:
                print(f"[piece_tau_cal] fallback to unmodified weights ({exc})", flush=True)
        meta_dict["piece_tau_cal"] = cal_info
    if rank == 0:
        assert folded_sd is not None
        os.makedirs(out_dir, exist_ok=True)
        tmp_pt = os.path.join(out_dir, "model.pt.tmp")
        torch.save(folded_sd, tmp_pt)
        os.replace(tmp_pt, os.path.join(out_dir, "model.pt"))

        cfg_export = dict(mcfg)
        cfg_export["checkpoint_loop"] = False
        cfg_export["seq_len"] = max(32768, int(mcfg["seq_len"]))
        tmp_cfg = os.path.join(out_dir, "config.json.tmp")
        with open(tmp_cfg, "w", encoding="utf-8") as f:
            json.dump({"model": cfg_export, "meta": meta_dict}, f, indent=2)
        os.replace(tmp_cfg, os.path.join(out_dir, "config.json"))
    if world > 1:
        dist.barrier()


def main():
    t_proc0 = time.perf_counter()
    args = parse()
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_ddp:
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    local = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")

    T = int(args.seq_len)
    B = max(world, int(args.batch))
    if device.type == "cpu":
        T = min(T, 512)
        B = max(world, min(B, 2 * world))
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = 1 if device.type == "cpu" else min(bl, max(1, int(args.micro)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    tmp_store_dir = None
    stream = None
    loader = None
    logf = None
    try:
        crop_warm_toks = (T // int(args.crop_warm_div)) if int(args.crop_warm_div) > 0 else 0
        ctok, ctok_path, stream, tmp_store_dir, prep_info = DP.build_sandbox_frac_store(
            data_dir=args.data,
            out_dir=args.out,
            seed=args.seed,
            frac=float(args.frac),
            T=T,
            B=B,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            is_cpu_only=(device.type == "cpu"),
            stage12_hygiene=bool(args.stage12_hygiene),
            win_copy_fix=bool(args.win_copy_fix),
            d4_wincats=bool(args.d4_wincats),
            crop_warm=crop_warm_toks,
            crop_warm_args_only=bool(args.crop_warm_args_only),
            doc_pack=bool(args.doc_pack),
            snake_qfix=bool(args.snake_qfix),
            d8_sysmacro=bool(args.d8_sysmacro),
            homoconj_bpe=bool(args.homoconj_bpe),
            smem_49k=bool(args.smem_49k),
            d1_res1=bool(args.d1_res1),
        )
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        kernel_set = M.configure_kernel_set(args.kernel_set, size="130m")
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        if ISF is not None:
            ISF.patch(M)
        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [None, []]
                if rank == 0:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                    obj = [ch, ln]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
                if rank == 0:
                    for line in sconv_bwd_lines:
                        print(line, flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            else:
                inkling_static_sconv.BWD_IMPL.clear()
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()
            if ISF is not None:
                ISF.compile_step_helpers()

        total_steps = max(1, stream.n // B)
        if device.type == "cpu":
            total_steps = min(total_steps, 4)
        mcfg = build_model_config(args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

        surf_specials = (
            *ctok.special_tokens.values(),
            *getattr(ctok, "system_bodies", {}).values(),
            ctok.bos_id,
            ctok.eos_id,
        )
        dirpmi_info = LEX.fit_and_install_stream_dirpmi_(
            model.embed.weight.data,
            model.lm_head.weight.data,
            stream=stream,
            vocab_size=ctok.vocab_size,
            eos_id=eos_id,
            specials=surf_specials,
            seed=args.seed,
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            priv_frac=float(args.dirpmi_frac),
        )
        if bool(args.use_dual_surface):
            surf_rows_all = LEX.surface_rows(
                ctok.pb,
                canon_lut,
                specials=surf_specials,
                idcore=bool(args.lex_idcore),
                punctlex=bool(args.lex_punct),
            ).to(device=device, dtype=torch.long)
            model.surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            model.head_surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        else:
            model.surface_rows = None
            model.head_surface_rows = None

        if device.type == "cuda":
            CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        warmup_steps = min(200, max(1, total_steps // 100))

        use_emb_slice = bool(args.emb_slice_adamh)
        opt = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, total_steps // 20)),
            emb_wd=(0.0 if use_emb_slice else 0.04),
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=float(args.head_row_eq),
            emb_slice_adamh=use_emb_slice,
            emb_slice_row_eq=(0.015 if use_emb_slice else 0.0),
        )
        if args.compile and device.type == "cuda":
            opt.warmup_compiled_helpers()

        mtp_cap_micro = max(16, min(int(args.mtp_cap) // n_micro, N_micro))
        mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
        mtp_mod.init_weights(args.seed)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_numel = sum(p.numel() for p in mtp_params)
        mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
        mtp_flat_views = []
        off_m = 0
        for p in mtp_params:
            nm = p.numel()
            fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm

        def _make_mtp_opt():
            return torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=(device.type == "cuda"),
            )

        mtp_opt = _make_mtp_opt()
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

        ce_chunk_eff = min(int(args.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works: list = []

        # Unified 24-slot category LUTs (`0..8` stock, `9,10` D9 hygiene, `22` CAT_MASKED, `23` CAT_PAD)
        w_tc_shell = 0.36
        w_reply = 0.28
        o2_late_cal = bool(args.o2_late_cal)
        anneal_min = 0.06 if o2_late_cal else 0.15
        LUT_N = 24
        w_dead_arr = [0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0] + [0.0] * (LUT_N - 9)
        w_ctx_arr = [0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0] + [0.0] * (LUT_N - 9)
        w_src_arr = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42] + [0.0] * (LUT_N - 9)
        w_synth_arr = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0] + [0.0] * (LUT_N - 9)
        w_copy_arr = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0] + [0.0] * (LUT_N - 9)
        w_hyg_arr = [0.0] * LUT_N
        w_hyg_arr[DP.CAT_HYG_RESP] = 0.11
        w_hyg_arr[DP.CAT_HYG_THINK] = 0.20
        mtp_arr = [0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0] + [0.0] * (LUT_N - 9)
        conj_arr = [True, False, True, True, False, False, False, False, True] + [False] * (LUT_N - 9)
        conj_arr[DP.CAT_HYG_RESP] = True
        conj_arr[DP.CAT_HYG_THINK] = True
        args_mask_arr = [0.0] * LUT_N
        args_mask_arr[6] = 1.0
        args_mask_arr[7] = 1.0

        w_dead_lut = torch.tensor(w_dead_arr, dtype=torch.float32, device=device)
        w_ctx_lut = torch.tensor(w_ctx_arr, dtype=torch.float32, device=device)
        w_src_lut = torch.tensor(w_src_arr, dtype=torch.float32, device=device)
        w_synth_lut = torch.tensor(w_synth_arr, dtype=torch.float32, device=device)
        w_copy_lut = torch.tensor(w_copy_arr, dtype=torch.float32, device=device)
        w_hyg_lut = torch.tensor(w_hyg_arr, dtype=torch.float32, device=device)
        w_flat_lut = torch.tensor(
            [1.0 if i <= 10 else 0.0 for i in range(LUT_N)], dtype=torch.float32, device=device
        )
        mtp_cat_lut = torch.tensor(mtp_arr, dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor(conj_arr, dtype=torch.bool, device=device)
        args_mask_lut = torch.tensor(args_mask_arr, dtype=torch.float32, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
        use_mtp_flag = bool(args.use_mtp)
        flat_ce_flag = bool(args.flat_ce)
        hyg_flag = bool(args.stage12_hygiene)
        wsd_shape_str = str(args.wsd_shape)
        forge_rare_flag = bool(args.forge_rare)

        rare_ident_gpu = None
        ctx_floor_cat_lut = None
        if forge_rare_flag:
            _ident_re = re.compile(rb"[A-Za-z_]")
            _v_sz = int(ctok.vocab_size)
            _n_fw = min(int(stream.n), 1024)
            _st_fw = max(1, int(stream.n) // max(1, _n_fw))
            _tok_cnt = np.zeros(_v_sz, dtype=np.int64)
            for _wf in range(_n_fw):
                _w_ids = stream.window((_wf * _st_fw) % max(1, int(stream.n)))[0]
                _tok_cnt += np.bincount(_w_ids.astype(np.int64), minlength=_v_sz)[:_v_sz]
            _spec_set = set(int(s) for s in surf_specials)
            _has_ident = np.zeros(_v_sz, dtype=bool)
            for _vid in range(min(_v_sz, len(ctok.pb))):
                if _vid not in _spec_set:
                    _raw_p = ctok.pb[_vid]
                    if _raw_p and _ident_re.search(_raw_p):
                        _has_ident[_vid] = True
            _seen_id_cnts = _tok_cnt[_has_ident & (_tok_cnt > 0)]
            _med_id_cnt = float(np.median(_seen_id_cnts)) if len(_seen_id_cnts) > 0 else 0.0
            rare_ident_gpu = torch.from_numpy(_has_ident & (_tok_cnt <= _med_id_cnt)).to(device=device, dtype=torch.bool)
            # 24-slot-safe (`0..23`): boosts only live context `{0, 2, 3, 4}` (never masked `9,10` D9 or `22,23`)
            ctx_floor_cat_lut = torch.tensor(
                [True, False, True, True, True] + [False] * (LUT_N - 5),
                dtype=torch.bool,
                device=device,
            )
            if rank == 0:
                print(
                    f"[forge_rare_id] sampled_wins={_n_fw} rare_ident={int(rare_ident_gpu.sum().item())}/{int(_has_ident.sum())} "
                    f"(med_cnt={_med_id_cnt:.1f})",
                    flush=True,
                )

        step_prep_ws = (
            ISF.StepPrepWorkspace(
                n_micro, micro, T, device,
                w_dead_lut, w_ctx_lut, w_src_lut, w_synth_lut, w_copy_lut,
                mtp_cat_lut, conj_cat_lut, phi_lut_gpu,
            )
            if ISF is not None
            else None
        )

        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False, cu_list=None):
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                step_1idx=step_1idx,
                total_steps=total_steps,
                peak_lr=peak_lr,
                warmup_steps=warmup_steps,
                wsd_decay=float(args.wsd_decay),
                anneal_min=anneal_min,
                o2_late_cal=o2_late_cal,
                wsd_shape=wsd_shape_str,
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                t_frac,
                has_conj_vocab=has_conj_vocab,
                use_mtp=use_mtp_flag,
                anneal_min=anneal_min,
                o2_late_cal=o2_late_cal,
                beta_conj_peak=float(args.beta_conj_peak),
                head_drop_peak=float(args.head_drop_peak),
            )
            if flat_ce_flag:
                w_lut_cur = w_flat_lut
            else:
                hyg_unmask = min(1.0, max(0.0, (t_frac - 0.75) / 0.10)) if hyg_flag else 0.0
                w_lut_cur = (
                    af_dead * (w_dead_lut + hyg_unmask * w_hyg_lut)
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )

            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                if cu_list is not None:
                    cu, mx = cu_list[m_i]
                else:
                    cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

                if step_prep_ws is not None and not (forge_rare_flag and not flat_ce_flag):
                    ids_1d, tgt_1d, w_m, a_mask_m, conj_m, w2_cand, w3_cand = step_prep_ws.prep_micro(
                        m_i,
                        ids_2d,
                        cats_2d,
                        eos_id=eos_id,
                        do_conj=(beta_conj_cur > 0.0),
                        do_mtp2=(mtp_active and lam2_cur > 0.0),
                        do_mtp3=(mtp_active and lam3_cur > 0.0),
                        w_lut_override=w_lut_cur,
                        pad_cat=DP.CAT_PAD,
                    )
                    w_tot_sum = w_tot_sum + w_m.sum()
                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = ids_1d.shape[0]
                        if w2_cand is not None:
                            k2 = min(mtp_cap_micro, N_loc - 1)
                            jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                            _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_sum = w2_tot_sum + w2_sel.sum()
                        if w3_cand is not None:
                            k3 = min(mtp_cap_micro, N_loc - 2)
                            jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                            _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                            w3_tot_sum = w3_tot_sum + w3_sel.sum()
                else:
                    tgt_2d = torch.roll(ids_2d, -1, dims=1)
                    cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                    boundary = (ids_2d == eos_id) | (tgt_2d == eos_id) | (cat_tgt_2d == DP.CAT_PAD)
                    boundary[:, -1] = True
                    valid = (~boundary).reshape(-1)
                    vf = valid.to(torch.float32)

                    ids_1d = ids_2d.reshape(-1)
                    tgt_1d = tgt_2d.reshape(-1)
                    cat_idx = cat_tgt_2d.reshape(-1).long()

                    w_m = w_lut_cur.index_select(0, cat_idx) * vf
                    if forge_rare_flag and not flat_ce_flag:
                        is_ctx_m = ctx_floor_cat_lut.index_select(0, cat_idx) & valid
                        is_rare_ctx_m = is_ctx_m & rare_ident_gpu.index_select(0, tgt_1d)
                        w_m_boost = torch.where(is_rare_ctx_m, torch.maximum(w_m, (0.42 * af_src) * vf), w_m)
                        ctx_orig = torch.where(is_ctx_m, w_m, 0.0).sum()
                        ctx_new = torch.where(is_ctx_m, w_m_boost, 0.0).sum()
                        ctx_scale = torch.where(ctx_new > 1e-8, ctx_orig / ctx_new.clamp(min=1e-8), torch.ones_like(ctx_orig))
                        w_m = torch.where(is_ctx_m, w_m_boost * ctx_scale, w_m)
                    a_mask_m = args_mask_lut.index_select(0, cat_idx) * vf
                    w_tot_sum = w_tot_sum + w_m.sum()

                    if beta_conj_cur > 0.0:
                        raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                        use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                        conj_m = torch.where(use_conj, raw_phi, -1)
                    else:
                        conj_m = None

                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = valid.shape[0]
                        if lam2_cur > 0.0 and N_loc >= 2:
                            valid2 = valid[:-1] & valid[1:]
                            w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                            k2 = min(mtp_cap_micro, N_loc - 1)
                            jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                            _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_sum = w2_tot_sum + w2_sel.sum()
                        if lam3_cur > 0.0 and N_loc >= 3:
                            valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                            w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                            k3 = min(mtp_cap_micro, N_loc - 2)
                            jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                            _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                            w3_sel = w3_cand.index_select(0, idx3)
                            w3_tot_sum = w3_tot_sum + w3_sel.sum()

                micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None:
                gW_acc.zero_()

            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
            args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)

            W_det = opt.head_act.detach() if mtp_active else None
            emb_det = model.embed.weight.detach() if mtp_active else None
            surf_rows_mtp = model.surface_rows if mtp_active else None

            for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                if n_micro == 1:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                else:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    gW_acc.add_(ce_ws.gW_fp32_pad)
                    if is_last:
                        if world > 1 and dist.get_backend() != "gloo":
                            head_works.append(
                                dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                            )
                        elif world > 1:
                            head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                        else:
                            opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])

                args_nll_sum = args_nll_sum + args_stats_out[0]
                args_cnt_sum = args_cnt_sum + args_stats_out[1]
                loss_step = loss_step + loss_m.detach()

                tot_m = loss_m
                if mtp_active:
                    if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                        m2 = idx2.numel()
                        h2_in = h.index_select(0, idx2)
                        e1_2 = LEX.gather_mtp(tgt_1d, idx2, 0, emb_det, surf_rows_mtp)
                        z2 = mtp_mod.head2(h2_in, e1_2)
                        tgt2 = tgt_1d.index_select(0, idx2 + 1)
                        loss2 = CK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                            w_stats[1], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam2_cur * loss2
                    if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                        m3 = idx3.numel()
                        h3_in = h.index_select(0, idx3)
                        e1_3 = LEX.gather_mtp(tgt_1d, idx3, 0, emb_det, surf_rows_mtp)
                        e2_3 = LEX.gather_mtp(tgt_1d, idx3, 1, emb_det, surf_rows_mtp)
                        z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                        tgt3 = tgt_1d.index_select(0, idx3 + 2)
                        loss3 = CK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                            w_stats[2], None, 8.0, mtp_ws, None, None, None,
                            None, 0.0, False, 0.0,
                        )
                        tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()

            mtp_work = None
            if mtp_active and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
            st = opt.step(
                lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

            args_nll_t = (args_nll_sum / args_cnt_sum.clamp(min=1.0)).detach()
            return loss_step, args_nll_t, lr_cur / max(1e-12, peak_lr), st

        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights before `clock.init()`
        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            warm_loader = InklingLoader(
                stream, B, rank, world, 42 + args.seed, start_step=0, pin=True, micro=micro, eos_id=eos_id
            )
            b_ids, b_cats, b_cus = warm_loader.next_with_cu(device)
            warm_loader.stop()
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, cu_list=b_cus)
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
        compile_s = round(time.perf_counter() - t_comp0, 2)

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        torch.manual_seed(133700 + args.seed * 100 + rank)
        np.random.seed(133700 + args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
        if is_smoke_lane:
            hard_wall_s = 420.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))

        pc = model.param_counts()
        tok_step = B * T
        avg_kind = str(args.avg_kind)
        swa_every = max(0, int(args.swa_every))
        swa_start = float(args.swa_start)
        ema_every = max(1, int(args.ema_every))
        ema_start = float(args.ema_start)
        pema_gamma = float(args.power_ema_gamma)

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": str(args.variant_name),
                "avg_kind": avg_kind,
                "frac": float(args.frac),
                "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
                "dirpmi": dirpmi_info,
                "compile_s": compile_s,
                "params": {
                    "total": pc["total_params"],
                    "non_embedding": pc["non_embed_params"],
                    "embedding": pc["embed_params"],
                    "lm_head": pc["lm_head_params"],
                },
                "batch_windows": B,
                "micro": micro,
                "n_micro": n_micro,
                "seq_len": T,
                "tokens_per_step": tok_step,
                "total_steps": total_steps,
                "total_train_tokens": total_steps * tok_step,
                "peak_lr": peak_lr,
                "peak_adam_lr": peak_adam_lr,
                "peak_mtp_lr": peak_mtp_lr,
                "warmup_steps": warmup_steps,
                "wsd_decay": float(args.wsd_decay),
                "emb_slice_adamh": bool(args.emb_slice_adamh),
                "head_row_eq": float(args.head_row_eq),
                "min_lr_frac": 0.015,
                "seed": args.seed,
                "lr_mult": args.lr_mult,
                "kernel_set": kernel_set,
                "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
                "budget_seconds": raw_budget_s,
                "hard_wall_seconds": hard_wall_s,
            }
            with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                json.dump(plan, f, indent=2)
            print("PLAN", json.dumps(plan), flush=True)
            logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")

        loader = InklingLoader(
            stream, B, rank, world, 42 + args.seed, start_step=0,
            pin=(device.type == "cuda"), micro=micro, eos_id=eos_id,
        )
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0

        while step < total_steps:
            ids_bl, cats_bl, cu_list = loader.next_with_cu(device)
            clock.start()
            loss, args_nll_t, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False, cu_list=cu_list)
            next_step = step + 1
            t_frac_cur = min(1.0, max(0.0, (float(next_step) - 0.5) / float(max(1, total_steps))))
            if avg_kind == "swa_sph05" and swa_every > 0:
                if (next_step % swa_every == 0 and t_frac_cur >= swa_start) or next_step == total_steps:
                    opt.update_swa()
            elif avg_kind == "ema_slow_sph075" and total_steps > 0:
                if (next_step / float(total_steps)) >= ema_start and (next_step % ema_every == 0 or next_step == total_steps):
                    opt.update_ema(pema_gamma=pema_gamma)
            go = clock.stop()
            step = next_step
            losses.append(loss)
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == total_steps or not go:
                ls = torch.stack(losses).float().mean().item()
                args_nll = float(args_nll_t.item())
                dt = (time.perf_counter() - t_log) / max(1, n_log)
                if rank == 0:
                    mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    rec = {
                        "step": step,
                        "total_steps": total_steps,
                        "tokens": step * tok_step,
                        "loss": round(ls, 6),
                        "args_nll": round(args_nll, 6),
                        "lr_factor": round(lr_fac, 6),
                        "step_ms": round(dt * 1000.0, 2),
                        "tok_s": round(tok_step / max(1e-6, dt), 1),
                        "clock_s": round(float(clock.total()), 2),
                        "wall_s": round(time.perf_counter() - t_proc0, 2),
                        "mem_gb": round(mem_gb, 2),
                        **{k: round(float(v.item()), 4) for k, v in st.items()},
                    }
                    print(json.dumps(rec), flush=True)
                    if logf is not None:
                        logf.write(json.dumps(rec) + "\n")
                if not math.isfinite(ls):
                    raise SystemExit(f"non-finite loss at step {step}")
                losses, t_log, n_log = [], time.perf_counter(), 0

            if not go:
                stop_reason = "clock_budget"
                break
            if step >= total_steps:
                stop_reason = "completed_frac"
                break
            if step % 10 == 0:
                w_flag = torch.tensor(
                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0],
                    dtype=torch.int32,
                    device=device,
                )
                if world > 1:
                    dist.broadcast(w_flag, src=0)
                if bool(w_flag.item()):
                    stop_reason = "wall_guard"
                    break

        loader.stop()
        loader = None

        meta_end = {
            "variant": str(args.variant_name),
            "seed": int(args.seed),
            "avg_kind": avg_kind,
            "swa_snaps": int(opt.swa_n),
            "ema_snaps": int(opt.ema_n),
            "frac": float(args.frac),
            "step": int(step),
            "total_steps": int(total_steps),
            "tokens_seen": int(step * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock.total()), 3),
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(
            args.out,
            rank,
            world,
            opt,
            mcfg,
            meta_end,
            avg_kind=avg_kind,
            fold_piece_tau=bool(args.fold_piece_tau),
            model=model,
            ctok=ctok,
            stream=stream,
            tmp_store_dir=tmp_store_dir,
            data_dir=args.data,
            seed=int(args.seed),
            use_ddp=use_ddp,
            device=device,
            t_proc0=t_proc0,
            hard_wall_s=hard_wall_s,
        )
        meta_end["clock_seconds"] = round(float(clock.total()), 3)
        meta_end["wall_seconds"] = round(time.perf_counter() - t_proc0, 3)
        if rank == 0:
            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
    finally:
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
