"""Main Line v2 baseline submission (`v1_130m`) with full Gen-16 3-way Area A7 stack (`#90c1a4b`):
  - Part 1 (`@sr-47`, Gen-13 `cuda_kernels.py`): zero-spill SM90 `reg1024`/`smem256` auto-selected CE,
    `out_dtype=torch.float32` Hopper `addmm`, cross-micro `gW_fp32_pad`, `FusedBatchedMTPDenseBF16CE`,
    zero-copy `unit_grad_out=True` backward, and `ws.world > 1` DDP guard.
  - Part 2 (`@sr-48`, SM90 Gen-5 `lexical.py`): `128`-bit vectorized `MLP=4` multi-row CTA `DualSurface` `embed`/compose/fold,
    wide-1024 `ATOMG.E.ADD.F32x4` sorted `embed` bwd, zero-split `BLOCK_D=512` `ALIGN16` CSR `scatter_surface_grad_`, and
    direct cross-micro `begin_step_embed_grad` / `finish_step_embed_grad` (`0.0 ULP` bit-exact).
  - Part 3 (`@sr-25`, SM90 Gen-3 `v14` `mtp_kernels.py` + 1-shot detached `LEX.embed` MTP gather): 44 zero-spill SM90
    NVRTC kernels (2-stage tile-parallel `doc_boundaries` + `defer_doc_sync=True`, batched `2*n_micro` `topk`,
    single-alloc `MTPForkGather`, `FusedDualMTPHorizonOp` `horizon_heads_dual_forward` + co-located `w_proj_both` `bmm`
    + `comm_pack` NVLink `all_reduce` overlap, and vectorized `FusedMTPAdamW(..., zero_grad_after_step=True)`).
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_orig_judge_tmp = os.environ.get("TMPDIR") or ""
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_run_tag_env = os.environ.get("NANOTB_RUN_TAG", f"local_{os.getppid()}")
_shared_tmp = f"/tmp/nanotb_tmp_{os.getuid()}_{_run_tag_env}"
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_p{os.getpid()}_r{_local_rank_env}"
os.makedirs(_shared_tmp, mode=0o755, exist_ok=True)
for _jit_sub in ("triton", "inductor", "torch_ext", "nvrtc"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
# Unconditionally override judge.py noexec FUSE TMPDIR/TORCHINDUCTOR_CACHE_DIR onto exec-enabled /tmp
# before importing torch/triton so Inductor CxxBuild/dlopen never hits EPERM at 1.2B.
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ["CUDA_CACHE_PATH"] = f"{_jit_root}/nvrtc"
os.environ["TMPDIR"] = _shared_tmp
os.environ["TEMP"] = _shared_tmp
os.environ["TMP"] = _shared_tmp
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = _shared_tmp
atexit.register(shutil.rmtree, _jit_root, True)

def _detect_smoke_mode() -> bool:
    if os.environ.get("NANOTB_SMOKE") == "1":
        return True
    bpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget.json")
    if os.path.isfile(bpath):
        try:
            import json as _j
            with open(bpath, "r", encoding="utf-8") as _bf:
                return bool(_j.load(_bf).get("smoke", False))
        except Exception:
            return False
    return False


_IS_SMOKE_DEFAULT = _detect_smoke_mode()
FRAC = float(os.environ.get("V2_FRAC", "0.1"))
A7_PARITY_STEPS = int(os.environ.get("A7_PARITY_STEPS", "0"))
A7_ABBA_BLOCKS = int(os.environ.get("A7_ABBA_BLOCKS", "0"))
A7_MICROBENCH = int(os.environ.get("A7_MICROBENCH", "1"))
A7_ALL4_BENCH = int(os.environ.get("A7_ALL4_BENCH", "0" if _IS_SMOKE_DEFAULT else "1"))

import argparse
import datetime
import json
import math
import queue
import sys
import threading
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

try:
    import torch._inductor.config as _ind_cfg
    _ind_cfg.cpp_cache_precompile_headers = False
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import a7_ladder_bench as ALB
import cuda_kernels as CK
import data_prep as DP
import gen5_lexical as GEN5_LEX
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import mtp_kernels as MK
import optim_zero1 as OZ
import stock_cuda_kernels as STOCK_CK
import stock_lexical as STOCK_LEX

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
    ap.add_argument("--ce_chunk", type=int, default=32768)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET['130m'] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
    )
    ap.add_argument("--a7_parity_steps", type=int, default=A7_PARITY_STEPS)
    ap.add_argument("--a7_abba_blocks", type=int, default=A7_ABBA_BLOCKS)
    ap.add_argument("--a7_all4_bench", type=int, default=A7_ALL4_BENCH)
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
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(args.act_ckpt),
        full_attn_every=6,
        full_attn_offset=3,
        use_split_band=True,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


class InklingLoader:
    """Background prefetch loader: Levanter linear window permutation `(a * i + b) % n`, slice `[rank*bl : (rank+1)*bl]`."""

    def __init__(self, stream: DP.FracInklingStream, B: int, rank: int, world: int, data_seed: int, start_step: int, pin: bool = True):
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
        self.q: queue.Queue = queue.Queue(maxsize=3)
        self._stop = threading.Event()
        self._thr = threading.Thread(target=self._run, args=(int(start_step),), daemon=True)
        self._thr.start()

    def wid(self, i: int) -> int:
        return (self.a * (i % self.n) + self.b) % self.n

    def _run(self, start_s: int):
        s = start_s
        while not self._stop.is_set():
            pairs = [self.st.window(self.wid(s * self.B + j)) for j in range(self.lo, self.lo + self.bl)]
            ids = torch.from_numpy(np.stack([p[0] for p in pairs]))
            cats = torch.from_numpy(np.stack([p[1] for p in pairs]))
            if self.pin:
                ids = ids.pin_memory()
                cats = cats.pin_memory()
            while not self._stop.is_set():
                try:
                    self.q.put((ids, cats), timeout=0.2)
                    break
                except queue.Full:
                    continue
            s += 1

    def next(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        ids, cats = self.q.get()
        non_blk = self.pin and (device.type == "cuda")
        return ids.to(device, non_blocking=non_blk), cats.to(device, non_blocking=non_blk)

    def stop(self):
        self._stop.set()
        try:
            while not self.q.empty():
                self.q.get_nowait()
        except Exception:
            pass
        if self._thr.is_alive():
            self._thr.join(timeout=2.0)


class _MTPHorizonHead(torch.nn.Module):
    def __init__(self, d: int, n_ctx_toks: int = 1, eps: float = 1e-6):
        super().__init__()
        self.d = int(d)
        self.eps = float(eps)
        self._use_fused = True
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
        if getattr(self, "_use_fused", True) and h_sel.is_cuda and h_sel.dtype in (torch.bfloat16, torch.float32):
            return MK.horizon_head_forward(self, h_sel, *e_toks)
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
):
    t_frac = min(1.0, max(0.0, (float(step_1idx) - 0.5) / float(max(1, total_steps))))
    warm = min(1.0, float(step_1idx) / float(max(1, warmup_steps)))
    stable_end = max(0.0, 1.0 - wsd_decay)
    if t_frac <= stable_end:
        wsd_f = 1.0
        cd_prog = 0.0
    else:
        cd_prog = min(1.0, max(0.0, (t_frac - stable_end) / max(1e-6, wsd_decay)))
        wsd_f = max(min_lr_frac, 1.0 - (1.0 - min_lr_frac) * cd_prog)
    lr = peak_lr * min(warm, wsd_f)

    if t_frac <= anneal_start:
        af = 1.0
    else:
        a_prog = min(1.0, max(0.0, (t_frac - anneal_start) / max(1e-6, 1.0 - anneal_start)))
        af = 1.0 - (1.0 - anneal_min) * a_prog
    mom_cd_frac = cd_prog if mom_cooldown else 0.0
    return t_frac, lr, af, mom_cd_frac


def compute_aux_schedules(t_frac: float, has_conj_vocab: bool, use_mtp: bool, anneal_min: float = 0.15):
    anneal_start = 0.60
    anneal_min_dead = 0.15
    anneal_min_src = max(0.50, float(anneal_min))
    stage1_end = 0.12
    stage2_end = 0.65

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

    beta_conj = (0.10 * stg12_scale) if has_conj_vocab else 0.0
    lam2 = (0.12 * stg12_scale) if use_mtp else 0.0
    lam3 = (0.06 * stg12_scale) if use_mtp else 0.0
    head_drop = 0.03 * (1.0 if t_frac <= 0.82 else max(0.0, 1.0 - (t_frac - 0.82) / 0.18))
    return af_dead, af_src, w6_cur, w7_cur, beta_conj, lam2, lam3, head_drop


def save_submission_checkpoint(
    out_dir: str,
    rank: int,
    world: int,
    opt: OZ.ShardedInklingMuonH,
    mcfg: dict,
    meta_dict: dict,
):
    """Exports Spec 8.2 checkpoint (`model.pt` with folded DualSurface + `config.json`) into `out_dir`."""
    M.LEX = LEX
    OZ.LEX = LEX
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)

    def _save_r0():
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
        return True

    ALB.rank0_try_broadcast(rank, world, _save_r0, fallback=True, tag="save_submission_checkpoint")


def build_merged_shape_runner(args, ctok, canon_lut, phi_arr, stream, device, rank: int, world: int, B: int, micro: int, n_micro: int):
    """Constructs model, optimizer, 3-way A7 workspaces, and `run_step` (supporting `use_a7=True` vs stock `use_a7=False`)."""
    T = int(args.seq_len)
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    total_steps = max(1, stream.n // B)
    mcfg = build_model_config(args, ctok)
    need_stock_ref = bool(int(args.a7_all4_bench) == 1 or int(args.a7_parity_steps) > 0 or int(args.a7_abba_blocks) > 0)

    M.LEX = LEX
    OZ.LEX = LEX

    torch.manual_seed(133700 + int(args.seed) * 100 + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(133700 + int(args.seed) * 100 + rank)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(args.seed)

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    if device.type == "cuda":
        CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)
        if need_stock_ref:
            STOCK_CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))

    opt = OZ.ShardedInklingMuonH(
        model,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=min(200, max(2, total_steps // 20)),
        emb_wd=0.04,
        muon_wd=0.0,
        head_wd=0.0,
        head_row_eq=0.15,
    )
    if args.compile and device.type == "cuda":
        opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(int(args.mtp_cap) // n_micro, N_micro))
    mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(args.seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_numel = sum(p.numel() for p in mtp_params)
    mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
    _mtp_buf_dirty = [False]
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

    state_box = {
        "mtp_opt": _make_mtp_opt(),
        "cur_mode_a7": True,
    }
    state_box["fused_mtp_opt"] = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, state_box["mtp_opt"])

    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
        device=device, world=1, alloc_wgrad=False, alloc_z_cat=True,
    )
    ce_chunk_eff = min(int(args.ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
        surf_rows=model.head_surface_rows,
    )

    mtp_ws_stock = None
    ce_ws_stock = None
    mtp_zero_amask = None
    gW_acc_stock = None
    args_stats_out = None
    if need_stock_ref or device.type != "cuda":
        mtp_ws_stock = STOCK_CK.DenseBF16CEWorkspace(
            chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=1, alloc_wgrad=False,
        )
        ce_ws_stock = STOCK_CK.DenseBF16CEWorkspace(
            chunk=min(16384, N_micro), vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=world, surf_rows=model.head_surface_rows,
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
        gW_acc_stock = torch.zeros_like(ce_ws_stock.gW_fp32_pad) if n_micro > 1 else None
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]

    head_works: list = []
    mtp_works: list = []

    w_tc_shell = 0.36
    w_reply = 0.28
    anneal_min = 0.15
    w_dead_np = np.array([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    w_ctx_np = np.array([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=np.float32)
    w_src_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=np.float32)
    w_synth_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    w_copy_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    w_dead_lut = torch.from_numpy(w_dead_np).to(device=device)
    w_ctx_lut = torch.from_numpy(w_ctx_np).to(device=device)
    w_src_lut = torch.from_numpy(w_src_np).to(device=device)
    w_synth_lut = torch.from_numpy(w_synth_np).to(device=device)
    w_copy_lut = torch.from_numpy(w_copy_np).to(device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
    mtp_prep_ws = MK.StepMTPPrepWorkspace(
        n_micro=n_micro,
        micro=micro,
        seq_len=T,
        mtp_cap_micro=mtp_cap_micro,
        phi_arr_or_gpu=phi_lut_gpu,
        conj_cat_lut=conj_cat_lut,
        mtp_cat_lut=mtp_cat_lut,
        eos_id=eos_id,
        device=device,
    )

    def sync_mode(want_a7: bool):
        want_a7 = bool(want_a7)
        M.LEX = LEX if want_a7 else STOCK_LEX
        OZ.LEX = LEX if want_a7 else STOCK_LEX
        cur = state_box["cur_mode_a7"]
        f_opt = state_box["fused_mtp_opt"]
        if want_a7 != cur and f_opt is not None:
            if cur and not want_a7:
                f_opt.sync_to_torch_opt()
            elif not cur and want_a7:
                f_opt.sync_from_torch_opt()
            state_box["cur_mode_a7"] = want_a7

    seed_base = 133700 + int(args.seed) * 100 + rank
    torch.manual_seed(seed_base)
    np.random.seed(seed_base)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed_base)

    def take_snapshot():
        return {
            "model_sd": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            "mtp_sd": {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()},
            "seed_base": seed_base,
        }

    def restore_snapshot(snap: dict):
        M.LEX = LEX
        OZ.LEX = LEX
        model.load_state_dict(snap["model_sd"])
        model.mark_weights_dirty()
        mtp_mod.load_state_dict(snap["mtp_sd"])
        state_box["mtp_opt"] = _make_mtp_opt()
        state_box["fused_mtp_opt"] = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, state_box["mtp_opt"])
        state_box["cur_mode_a7"] = True
        mtp_flat_buf.zero_()
        _mtp_buf_dirty[0] = False
        opt.reset_from_model()
        opt.zero_grads()
        torch.manual_seed(snap["seed_base"])
        np.random.seed(snap["seed_base"])
        if device.type == "cuda":
            torch.cuda.manual_seed(snap["seed_base"])

    def run_step(
        ids_bl: torch.Tensor,
        cats_bl: torch.Tensor,
        step_1idx: int,
        zero_lr: bool = False,
        use_a7: bool = True,
    ):
        fused_mtp_opt = state_box["fused_mtp_opt"]
        mtp_opt = state_box["mtp_opt"]
        a7_on = bool(use_a7 and mtp_prep_ws is not None and fused_mtp_opt is not None)
        M.LEX = LEX if a7_on else STOCK_LEX
        OZ.LEX = LEX if a7_on else STOCK_LEX
        mtp_mod.head2._use_fused = a7_on
        mtp_mod.head3._use_fused = a7_on

        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
            step_1idx=step_1idx,
            total_steps=total_steps,
            peak_lr=peak_lr,
            warmup_steps=warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)

        if a7_on:
            w_lut_9_np = (
                np.float32(af_dead) * w_dead_np
                + np.float32(af_cur) * w_ctx_np
                + np.float32(af_src) * w_src_np
                + np.float32(w6_cur) * w_synth_np
                + np.float32(w7_cur) * w_copy_np
            )
            micro_inputs, w_stats = mtp_prep_ws.run_prep(
                ids_bl,
                cats_bl,
                w_lut_9_np.tolist(),
                beta_conj_cur,
                lam2_cur,
                lam3_cur,
                M.doc_boundaries,
                defer_doc_sync=True,
            )
        else:
            w_lut_cur = (
                af_dead * w_dead_lut
                + af_cur * w_ctx_lut
                + af_src * w_src_lut
                + w6_cur * w_synth_lut
                + w7_cur * w_copy_lut
            )
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)

                tgt_2d = torch.roll(ids_2d, -1, dims=1)
                cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
                boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
                boundary[:, -1] = True
                valid = (~boundary).reshape(-1)
                vf = valid.to(torch.float32)

                ids_1d = ids_2d.reshape(-1)
                tgt_1d = tgt_2d.reshape(-1)
                cat_idx = cat_tgt_2d.reshape(-1).long()

                w_m = w_lut_cur.index_select(0, cat_idx) * vf
                a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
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

                micro_inputs.append(
                    (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, None, idx3, w3_sel, None, None)
                )
            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])

        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

        opt.zero_grads()
        if (not a7_on) or _mtp_buf_dirty[0]:
            mtp_flat_buf.zero_()
            _mtp_buf_dirty[0] = False
        if (not a7_on) or mtp_active:
            _mtp_buf_dirty[0] = bool(mtp_active)
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
        head_works.clear()
        mtp_works.clear()

        W_det = opt.head_act.detach() if mtp_active else None
        emb_det = None
        e_step_all = None
        emb_stride_step = 0
        if a7_on:
            ce_ws.reset_step_stats()
            if mtp_active:
                t0_ids = micro_inputs[0][13] if micro_inputs else None
                if t0_ids is not None and t0_ids.numel() > 0:
                    emb_stride_step = int(t0_ids.numel())
                    if t0_ids.data_ptr() == mtp_prep_ws.tok_emb_ids_all.data_ptr():
                        tok_ids_step = mtp_prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride_step]
                    else:
                        tok_ids_step = torch.cat([mi[13] for mi in micro_inputs], dim=0)
                    e_step_all = LEX.embed(tok_ids_step, model.embed.weight.detach(), model.surface_rows)
            LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
            micro_inputs = mtp_prep_ws.resolve_doc_slices(micro_inputs)
        else:
            LEX.finish_step_embed_grad()
            if gW_acc_stock is not None:
                gW_acc_stock.zero_()
            loss_step = torch.zeros((), dtype=torch.float32, device=device)
            args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
            args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)
            if mtp_active:
                emb_det = model.embed.weight.detach()
                if model.surface_rows is not None and model.surface_rows.numel() > 0:
                    emb_det = STOCK_LEX.compose_vocab(emb_det, model.surface_rows)

        try:
            for m_i, (
                ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
                idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, tok_ids_m,
            ) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
                do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
                if a7_on and (do_m2 or do_m3):
                    h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(
                        h, idx2 if do_m2 else None, idx3 if do_m3 else None, True
                    )
                else:
                    h_for_ce, h2_in, h3_in = h, None, None

                if a7_on:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                        (opt.g_head_sh if is_last else None),
                        (head_works if is_last else None),
                        None,
                        conj_m, beta_conj_cur, True, 0.0,
                        (m_i > 0), is_last, True, 0, True,
                    )
                else:
                    if n_micro == 1:
                        loss_m = STOCK_CK.FusedDenseBF16CE.apply(
                            h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], w_work, 1.0, ce_ws_stock, opt.g_head_sh, head_works, args_stats_out,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                    else:
                        loss_m = STOCK_CK.FusedDenseBF16CE.apply(
                            h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws_stock, None, None, args_stats_out,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                        gW_acc_stock.add_(ce_ws_stock.gW_fp32_pad)
                        if is_last:
                            if world > 1 and dist.get_backend() != "gloo":
                                head_works.append(
                                    dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc_stock, op=dist.ReduceOp.AVG, async_op=True)
                                )
                            elif world > 1:
                                head_works.append(dist.all_reduce(gW_acc_stock, op=dist.ReduceOp.AVG, async_op=True))
                            else:
                                opt.g_head_sh.copy_(gW_acc_stock[: opt.g_head_sh.shape[0]])
                    args_nll_sum = args_nll_sum + args_stats_out[0]
                    args_cnt_sum = args_cnt_sum + args_stats_out[1]
                    loss_step = loss_step + loss_m.detach()

                tot_m = loss_m
                if mtp_active:
                    if a7_on:
                        e_all = (
                            e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
                            if e_step_all is not None
                            else None
                        )
                        m2 = idx2.numel() if do_m2 else 0
                        m3 = idx3.numel() if do_m3 else 0
                        if do_m2 and do_m3:
                            mtp_comm = (
                                (mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None))
                                if (is_last and world > 1 and dist.get_backend() != "gloo")
                                else None
                            )
                            z2, z3 = MK.horizon_heads_dual_forward(
                                mtp_mod,
                                h2_in,
                                h3_in,
                                e_all[:m2],
                                e_all[m2 : m2 + m3],
                                e_all[m2 + m3 : m2 + 2 * m3],
                                mtp_comm,
                            )
                            loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                                z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats,
                                lam2_cur, lam3_cur, 8.0, mtp_ws, True, True,
                            )
                            tot_m = tot_m + loss_mtp
                        else:
                            if do_m2:
                                z2 = mtp_mod.head2(h2_in, e_all[:m2])
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2_pre, w2_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 1,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if do_m3:
                                z3 = mtp_mod.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3_pre, w3_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 2,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                    else:
                        if do_m2:
                            m2 = idx2.numel()
                            h2_in_s = h.index_select(0, idx2)
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                            z2 = mtp_mod.head2(h2_in_s, e1_2)
                            tgt2 = tgt_1d.index_select(0, idx2 + 1)
                            loss2 = STOCK_CK.FusedDenseBF16CE.apply(
                                z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                                w_stats[1], None, 8.0, mtp_ws_stock, None, None, None,
                                None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam2_cur * loss2
                        if do_m3:
                            m3 = idx3.numel()
                            h3_in_s = h.index_select(0, idx3)
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                            z3 = mtp_mod.head3(h3_in_s, e1_3, e2_3)
                            tgt3 = tgt_1d.index_select(0, idx3 + 2)
                            loss3 = STOCK_CK.FusedDenseBF16CE.apply(
                                z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                                w_stats[2], None, 8.0, mtp_ws_stock, None, None, None,
                                None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()
        finally:
            if a7_on:
                LEX.finish_step_embed_grad()

        if a7_on:
            loss_step, args_nll_sum, args_cnt_sum = ce_ws.read_step_stats()

        mtp_work = mtp_works[0] if mtp_works else None
        if mtp_work is None and mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = ce_ws.gW_fp32_pad if a7_on else (gW_acc_stock if (n_micro > 1) else ce_ws_stock.gW_fp32_pad)
        st = opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
        )

        if mtp_active:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                if a7_on:
                    fused_mtp_opt.clip_and_step(mtp_lr, zero_grad_after_step=True)
                    _mtp_buf_dirty[0] = False
                else:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

        args_nll_t = (args_nll_sum / args_cnt_sum.clamp(min=1.0)).detach()
        args_nll = args_nll_t if a7_on else float(args_nll_t.item())
        return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

    return {
        "model": model,
        "mtp_mod": mtp_mod,
        "opt": opt,
        "mcfg": mcfg,
        "total_steps": total_steps,
        "run_step": run_step,
        "take_snapshot": take_snapshot,
        "restore_snapshot": restore_snapshot,
        "sync_mode": sync_mode,
        "state_box": state_box,
    }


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
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = min(bl, max(1, int(args.micro)))
    while bl % micro != 0 and micro > 1:
        micro -= 1
    n_micro = bl // micro
    N_micro = micro * T

    tmp_store_dir = None
    stream = None
    loader = None
    logf = None
    try:
        _store_tmp_base = _orig_judge_tmp if (_orig_judge_tmp and os.path.isdir(_orig_judge_tmp)) else _shared_tmp
        tempfile.tempdir = _store_tmp_base
        try:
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
            )
        finally:
            tempfile.tempdir = _shared_tmp
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        kernel_set = M.configure_kernel_set(args.kernel_set, size="130m")
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)

        if device.type == "cuda":
            MK.get_mtp_kernels()
        import test_a7_fp32 as T_A7P1
        import test_a7_part3_fp32 as T_A7P3
        import test_a7_merged_e2e as T_A7E2E

        def _bench_part2_gen5_vs_stock() -> dict:
            surf_specials_b = (
                *ctok.special_tokens.values(),
                *getattr(ctok, "system_bodies", {}).values(),
                ctok.bos_id,
                ctok.eos_id,
            )
            sr_b = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials_b).to(device=device, dtype=torch.long)
            v_b = int(sr_b.shape[0])
            w0_np, _ = stream.window(0)
            w1_np, _ = stream.window(min(1, max(0, stream.n - 1)))
            ids_64k = torch.cat([
                torch.from_numpy(np.asarray(w0_np, dtype=np.int64)),
                torch.from_numpy(np.asarray(w1_np, dtype=np.int64)),
            ], dim=0).to(device=device, dtype=torch.long)
            if ids_64k.numel() < 65536:
                ids_64k = ids_64k.repeat((65536 + max(1, ids_64k.numel()) - 1) // max(1, ids_64k.numel()))[:65536].contiguous()
            ids_32k_m = [
                ids_64k[:32768].contiguous(),
                ids_64k[32768:65536].contiguous(),
                torch.roll(ids_64k[:32768], shifts=137).contiguous(),
                torch.roll(ids_64k[32768:65536], shifts=509).contiguous(),
            ]

            def _ev_med_ms(fn_op, warm=25, iters=80):
                for _ in range(warm):
                    fn_op()
                torch.cuda.synchronize(device)
                st_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                en_ev = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
                for i_ev in range(iters):
                    st_ev[i_ev].record()
                    fn_op()
                    en_ev[i_ev].record()
                torch.cuda.synchronize(device)
                ts = sorted(s.elapsed_time(e) for s, e in zip(st_ev, en_ev))
                return round(float(ts[len(ts) // 2]), 4)

            p2_out = {}
            for s_lbl, d_b, nm_b, ntok_b, k_b in (
                ("130M", 512, 1, 65536, 3072),
                ("300M", 768, 1, 65536, 3072),
                ("520M", 1024, 4, 32768, 768),
                ("1.2B", 2048, 4, 32768, 768),
            ):
                w_emb = (torch.randn((v_b, d_b), device=device, dtype=torch.float32) * 0.04).requires_grad_(True)
                STOCK_LEX.zero_non_owner_(w_emb.data, sr_b)
                dy_l = [torch.randn((ntok_b, d_b), device=device, dtype=torch.bfloat16) * 0.02 for _ in range(nm_b)]
                gw_ref = torch.randn((v_b, d_b), device=device, dtype=torch.float32) * 0.01
                gw_buf = torch.empty_like(gw_ref)
                head_bf16 = (torch.randn((v_b, d_b), device=device, dtype=torch.bfloat16) * 0.04)
                ids_l = [ids_64k] if nm_b == 1 else ids_32k_m
                tok_step_m = ids_64k[: nm_b * 3 * k_b].contiguous()

                # GPU exactness check: Gen-6 vs Gen-5 across fwd, bwd+hook, scatter, fold, mtp
                y5_chk = GEN5_LEX.embed(ids_l[0], w_emb.detach(), sr_b)
                y6_chk = LEX.embed(ids_l[0], w_emb.detach(), sr_b)
                assert torch.equal(y5_chk, y6_chk), f"Gen6 vs Gen5 embed fwd mismatch at {s_lbl}"
                m5_chk = GEN5_LEX.embed(tok_step_m, w_emb.detach(), sr_b)
                m6_chk = LEX.embed(tok_step_m, w_emb.detach(), sr_b)
                assert torch.equal(m5_chk, m6_chk), f"Gen6 vs Gen5 mtp embed mismatch at {s_lbl}"
                s5_chk = GEN5_LEX.scatter_surface_grad_(gw_ref.clone(), sr_b)
                s6_chk = LEX.scatter_surface_grad_(gw_ref.clone(), sr_b)
                assert torch.equal(s5_chk, s6_chk), f"Gen6 vs Gen5 csr scatter mismatch at {s_lbl}"
                f5_chk = GEN5_LEX.fold_surface_rows_(head_bf16.clone(), sr_b)
                f6_chk = LEX.fold_surface_rows_(head_bf16.clone(), sr_b)
                assert torch.equal(f5_chk, f6_chk), f"Gen6 vs Gen5 fold mismatch at {s_lbl}"
                del y5_chk, y6_chk, m5_chk, m6_chk, s5_chk, s6_chk, f5_chk, f6_chk

                def _stock_step():
                    w_emb.grad = torch.zeros_like(w_emb)
                    for mi_b in range(nm_b):
                        y_s = STOCK_LEX.embed(ids_l[mi_b], w_emb, sr_b)
                        y_s.backward(dy_l[mi_b])
                    gw_buf.copy_(gw_ref)
                    STOCK_LEX.scatter_surface_grad_(gw_buf, sr_b)
                    STOCK_LEX.fold_surface_rows_(head_bf16, sr_b)
                    emb_d = STOCK_LEX.compose_vocab(w_emb.detach(), sr_b)
                    _ = emb_d.index_select(0, tok_step_m)

                def _gen5_step():
                    w_emb.grad = torch.zeros_like(w_emb)
                    GEN5_LEX.begin_step_embed_grad(w_emb, sr_b)
                    for mi_b in range(nm_b):
                        y_f = GEN5_LEX.embed(ids_l[mi_b], w_emb, sr_b)
                        y_f.backward(dy_l[mi_b])
                    GEN5_LEX.finish_step_embed_grad()
                    gw_buf.copy_(gw_ref)
                    GEN5_LEX.scatter_surface_grad_(gw_buf, sr_b)
                    GEN5_LEX.fold_surface_rows_(head_bf16, sr_b)
                    _ = GEN5_LEX.embed(tok_step_m, w_emb.detach(), sr_b)

                def _gen6_step():
                    w_emb.grad = torch.zeros_like(w_emb)
                    LEX.begin_step_embed_grad(w_emb, sr_b, n_micro=nm_b)
                    for mi_b in range(nm_b):
                        y_f = LEX.embed(ids_l[mi_b], w_emb, sr_b)
                        y_f.backward(dy_l[mi_b])
                    LEX.finish_step_embed_grad()
                    gw_buf.copy_(gw_ref)
                    LEX.scatter_surface_grad_(gw_buf, sr_b)
                    LEX.fold_surface_rows_(head_bf16, sr_b)
                    _ = LEX.embed(tok_step_m, w_emb.detach(), sr_b)

                ms_s = _ev_med_ms(_stock_step)
                ms_g5 = _ev_med_ms(_gen5_step)
                ms_g6 = _ev_med_ms(_gen6_step)
                ms_fwd_g5 = _ev_med_ms(lambda: GEN5_LEX.embed(ids_l[0], w_emb.detach(), sr_b))
                ms_fwd_g6 = _ev_med_ms(lambda: LEX.embed(ids_l[0], w_emb.detach(), sr_b))
                ms_scat_s = _ev_med_ms(lambda: (gw_buf.copy_(gw_ref), STOCK_LEX.scatter_surface_grad_(gw_buf, sr_b)))
                ms_scat_g5 = _ev_med_ms(lambda: (gw_buf.copy_(gw_ref), GEN5_LEX.scatter_surface_grad_(gw_buf, sr_b)))
                ms_scat_g6 = _ev_med_ms(lambda: (gw_buf.copy_(gw_ref), LEX.scatter_surface_grad_(gw_buf, sr_b)))
                ms_fold_s = _ev_med_ms(lambda: STOCK_LEX.fold_surface_rows_(head_bf16, sr_b))
                ms_fold_g5 = _ev_med_ms(lambda: GEN5_LEX.fold_surface_rows_(head_bf16, sr_b))
                ms_fold_g6 = _ev_med_ms(lambda: LEX.fold_surface_rows_(head_bf16, sr_b))
                p2_out[s_lbl] = {
                    "step_stock_ms": ms_s,
                    "step_gen5_ms": ms_g5,
                    "step_gen6_ms": ms_g6,
                    "gen6_vs_stock_saved_ms": round(ms_s - ms_g6, 4),
                    "gen6_vs_gen5_saved_ms": round(ms_g5 - ms_g6, 4),
                    "gen6_vs_stock_x": round(ms_s / max(1e-6, ms_g6), 3),
                    "gen6_vs_gen5_x": round(ms_g5 / max(1e-6, ms_g6), 3),
                    "embed_fwd_gen5_ms": ms_fwd_g5,
                    "embed_fwd_gen6_ms": ms_fwd_g6,
                    "csr_scatter_stock_ms": ms_scat_s,
                    "csr_scatter_gen5_ms": ms_scat_g5,
                    "csr_scatter_gen6_ms": ms_scat_g6,
                    "fold_bf16_stock_ms": ms_fold_s,
                    "fold_bf16_gen5_ms": ms_fold_g5,
                    "fold_bf16_gen6_ms": ms_fold_g6,
                }
                del w_emb, dy_l, gw_ref, gw_buf, head_bf16
            print("A7_PART2_GEN6_MICRO", json.dumps(p2_out), flush=True)
            return p2_out

        if int(args.a7_all4_bench) == 1 and device.type == "cuda" and T == 32768:
            def _run_merged_unit_and_micro():
                with torch.random.fork_rng(devices=[device]):
                    T_A7P1.test_part1_head_and_mtp(device)
                    T_A7P1.test_part2_and_part3_interfaces(device)
                    T_A7P3.run_all_a7_part3_tests(device=device, verbose=True)
                    T_A7E2E.test_three_way_a7_e2e(device=device)
                    p2_mb = _bench_part2_gen5_vs_stock() if A7_MICROBENCH else {}
                    mb = T_A7P3.bench_a7_part3_subsystems(device=device) if A7_MICROBENCH else {}
                return {"ok": True, "p1_p2_p3_unit": True, "part2_microbench": p2_mb, "part3_microbench": mb}

            meta_end = ALB.run_a7_all4_suite(
                mode="a7_merged",
                base_args=args,
                ctok=ctok,
                ctok_path=ctok_path,
                canon_lut=canon_lut,
                phi_arr=phi_arr,
                stream=stream,
                prep_info=prep_info,
                device=device,
                rank=rank,
                world=world,
                kernel_set=kernel_set,
                build_shape_runner_fn=build_merged_shape_runner,
                unit_and_microbench_fn=_run_merged_unit_and_micro,
                M_mod=M,
                OZ_mod=OZ,
                inkling_static_sconv_mod=inkling_static_sconv,
                InklingLoader_cls=InklingLoader,
                clock_mod=clock,
                save_ckpt_fn=save_submission_checkpoint,
                t_proc0=t_proc0,
            )
            if rank == 0:
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
        else:
            sconv_bwd_choice = {}
            if device.type == "cuda":
                if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                    cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                    sconv_bwd_choice, sconv_bwd_lines = ALB.rank0_try_broadcast(
                        rank,
                        world,
                        lambda: inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20),
                        fallback=({c: "g2" for c in cs_list}, []),
                        tag="select_bwd_impl",
                    )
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

            raw_budget_s = float(clock.budget_seconds())
            is_smoke = False
            b_json_path = os.path.join(HERE, "budget.json")
            if os.path.isfile(b_json_path):
                try:
                    with open(b_json_path, "r", encoding="utf-8") as bf:
                        is_smoke = bool(json.load(bf).get("smoke", False))
                except Exception:
                    is_smoke = False
            is_smoke = is_smoke or (os.environ.get("NANOTB_SMOKE") == "1")
            if is_smoke or raw_budget_s <= 120.0:
                hard_wall_s = 395.0
            else:
                job_s = 23400.0 if raw_budget_s > 9000.0 else 10800.0
                hard_wall_s = max(raw_budget_s, job_s - 600.0)
            eff_reserve_s = min(20.0, float(args.wall_reserve_s)) if (is_smoke or raw_budget_s <= 120.0) else float(args.wall_reserve_s)
            wall_stop_s = max(30.0, hard_wall_s - eff_reserve_s)

            smoke_unit_info = {}
            if device.type == "cuda" and (A7_MICROBENCH or is_smoke):
                def _smoke_unit_and_micro():
                    with torch.random.fork_rng(devices=[device]):
                        t_u0 = time.perf_counter()
                        print("[smoke_unit] start T_A7P1.test_part1_head_and_mtp", flush=True)
                        T_A7P1.test_part1_head_and_mtp(device)
                        print(f"[smoke_unit] T_A7P1.part1 ok ({time.perf_counter() - t_u0:.2f}s)", flush=True)
                        T_A7P1.test_part2_and_part3_interfaces(device)
                        print(f"[smoke_unit] T_A7P1.part2_3 ok ({time.perf_counter() - t_u0:.2f}s)", flush=True)
                        u = T_A7P3.run_all_a7_part3_tests(device=device, verbose=True)
                        print(f"[smoke_unit] T_A7P3 ok ({time.perf_counter() - t_u0:.2f}s)", flush=True)
                        T_A7E2E.test_three_way_a7_e2e(device=device)
                        print(f"[smoke_unit] T_A7E2E ok ({time.perf_counter() - t_u0:.2f}s)", flush=True)
                        p2_mb = _bench_part2_gen5_vs_stock()
                        print(f"[smoke_unit] bench_a7_part2_gen5 ok ({time.perf_counter() - t_u0:.2f}s)", flush=True)
                        mb = T_A7P3.bench_a7_part3_subsystems(device=device)
                        print(f"[smoke_unit] bench_a7_part3 ok ({time.perf_counter() - t_u0:.2f}s)", flush=True)
                    return {"unit_ok": True, "nvrtc": u.get("nvrtc_sm90"), "part2_micro": p2_mb, "micro": mb}

                smoke_unit_info = ALB.rank0_try_broadcast(
                    rank, world, _smoke_unit_and_micro, fallback={}, tag="merged_unit_and_micro"
                )
                if isinstance(getattr(LEX, "_META_CACHE", None), dict):
                    LEX._META_CACHE.clear()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            runner = build_merged_shape_runner(
                args, ctok, canon_lut, phi_arr, stream, device, rank, world, B, micro, n_micro
            )
            model = runner["model"]
            opt = runner["opt"]
            mcfg = runner["mcfg"]
            total_steps = runner["total_steps"]
            run_step = runner["run_step"]
            take_snapshot = runner["take_snapshot"]
            restore_snapshot = runner["restore_snapshot"]

            t_comp0 = time.perf_counter()
            if args.compile and device.type == "cuda":
                init_snap = take_snapshot()
                warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                b_ids, b_cats = warm_loader.next(device)
                warm_loader.stop()
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, use_a7=True)
                torch.cuda.synchronize(device)
                del b_ids, b_cats
                restore_snapshot(init_snap)
                del init_snap
            compile_s = round(time.perf_counter() - t_comp0, 2)

            pc = model.param_counts()
            tok_step = B * T
            logf_box = [None]

            def _init_plan():
                os.makedirs(args.out, exist_ok=True)
                plan = {
                    "variant": "v1_130m",
                    "frac": float(args.frac),
                    "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
                    "compile_s": compile_s,
                    "kernel_set": kernel_set,
                    "sconv_bwd_impl": {str(k): v for k, v in sconv_bwd_choice.items()},
                    "params": pc,
                    "total_steps": total_steps,
                    "tokens_per_step": tok_step,
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)
                logf_box[0] = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
                return True

            ALB.rank0_try_broadcast(rank, world, _init_plan, fallback=True, tag="init_plan")
            logf = logf_box[0]

            loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
            model.train()
            step = 0
            stop_reason = "completed_frac"
            losses = []
            milestone_losses = {}
            post20_ms_local = []
            t_log = time.perf_counter()
            n_log = 0

            while step < total_steps:
                ids_bl, cats_bl = loader.next(device)
                next_step = step + 1
                t_step0 = time.perf_counter()
                clock.start()
                loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=next_step, zero_lr=False, use_a7=True)
                go = clock.stop()
                dt_step_ms = (time.perf_counter() - t_step0) * 1000.0

                step += 1
                if step > 20:
                    post20_ms_local.append(dt_step_ms)
                if step in (1, 2, 3, 50, 100, 150, 200):
                    milestone_losses[f"s{step}"] = loss.detach()
                losses.append(loss)
                n_log += 1

                if step % args.log_every == 0 or step <= 3 or step == total_steps or not go:
                    ls = torch.stack(losses).float().mean().item()
                    dt = (time.perf_counter() - t_log) / max(1, n_log)
                    if rank == 0:
                        mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                        anll_val = float(args_nll.item()) if isinstance(args_nll, torch.Tensor) else float(args_nll)
                        rec = {
                            "step": step,
                            "total_steps": total_steps,
                            "tokens": step * tok_step,
                            "loss": round(ls, 6),
                            "args_nll": round(anll_val, 6),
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
                if (is_smoke and step % 2 == 0) or step % 10 == 0:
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
                "variant": "v1_130m",
                "seed": int(args.seed),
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
            save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)
            med_ms_p20 = 0.0
            if post20_ms_local:
                ms_t = torch.tensor(post20_ms_local, dtype=torch.float32, device=device)
                if world > 1:
                    dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                med_ms_p20 = round(float(ms_t.median().item()), 2)
            if rank == 0:
                p200 = {"n": int(step), **{k: round(float(v.item()), 6) for k, v in milestone_losses.items()}, "med_step_ms_post20": med_ms_p20}
                if smoke_unit_info.get("micro"):
                    print("A7_MERGED_MICRO_TAIL", json.dumps(smoke_unit_info["micro"], sort_keys=True), flush=True)
                print("PARITY200_SUMMARY", json.dumps(p200), flush=True)
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)

        # Clean DDP teardown INSIDE `try:` (NEVER put `dist.barrier()` or `destroy_process_group()` in `finally:`)
        if loader is not None:
            loader.stop()
            loader = None
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
            tmp_store_dir = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    finally:
        if sys.exc_info()[0] is not None:
            import traceback
            print(f"[rank {rank}] UNCAUGHT EXCEPTION in train.py:", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
        LEX.finish_step_embed_grad()
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
