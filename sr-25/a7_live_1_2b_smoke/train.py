"""Main Line v2 baseline submission (`v1_130m`) with True Gen-16 3-Way Area A7 (`#90c1a4b`):
  - Part 1 (`@sr-47`, Gen-13 `cuda_kernels.py`): zero-spill SM90 `reg1024`/`smem256` auto-selected CE,
    `out_dtype=torch.float32` Hopper `addmm`, cross-micro `gW_fp32_pad`, `FusedBatchedMTPDenseBF16CE`,
    zero-copy `unit_grad_out=True` backward, and `ws.world > 1` DDP guard.
  - Part 2 (`@sr-48`, SM90 Gen-5 `lexical.py`): `100%` `LDG.E.128`/`STG.E.128` + `MLP=4` `DualSurface` `embed`/compose/fold,
    `BLOCK_D=1024` + `ATOMG.E.ADD.F32x4` sorted `embed` bwd, zero-split `BLOCK_D=512` CSR `scatter_surface_grad_`, and
    direct cross-micro `begin_step_embed_grad` / `finish_step_embed_grad` (`0.0 ULP` bit-exact).
  - Part 3 (`@sr-25`, SM90 Gen-3 `mtp_kernels.py` + 1-shot detached `LEX.embed` MTP gather): 44 zero-spill SM90
    NVRTC kernels (`StepMTPPrepWorkspace` with 2-stage tile-parallel `doc_boundaries` + batched `2*n_micro` `topk`,
    single-alloc `MTPForkGather`, `FusedDualMTPHorizonOp` `horizon_heads_dual_forward` + co-located `w_proj_both` `bmm`
    + `comm_pack` NVLink `all_reduce` overlap, and vectorized `FusedMTPAdamW(..., zero_grad_after_step=True)`).
"""
from __future__ import annotations

import os

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("CUDA_CACHE_PATH", f"{_jit_root}/nvrtc")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
import json
import math
import queue
import shutil
import sys
import threading
import time
import traceback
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
import gc
import a7_live12b_a4_bench as A7B
import cuda_kernels as CK
import data_prep as DP
import inkling_attn_fused
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import mtp_kernels as MK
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
        return ids.to(device, non_blocking=self.pin), cats.to(device, non_blocking=self.pin)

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
    folded_sd = opt.export_folded_eval_state_dict(use_ema_slow=False)
    payload = [0, ""]
    if rank == 0:
        try:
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
        except BaseException as exc:
            tb = traceback.format_exc()
            print(f"[rank 0] ERROR in save_submission_checkpoint:\n{tb}", flush=True)
            payload = [1, f"{type(exc).__name__}: {exc}"]
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[0] != 0:
        raise RuntimeError(f"save_submission_checkpoint failed on rank 0: {payload[1]}")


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
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        size_tag = "1_2b" if int(args.head_dim) == 128 else "130m"
        kernel_set = M.configure_kernel_set(args.kernel_set, size=size_tag)
        if kernel_set == "gd_joint_opt":
            inkling_attn_fused.set_kernel_set("gd_g1" if int(args.head_dim) == 64 else "gd_a2")
            M._InklingTritonAttn = inkling_attn_fused.ACTIVE_ATTN_CLS
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [None, [], None]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln, None]
                    except BaseException:
                        err_s = traceback.format_exc()
                        print(f"[select_bwd_impl] rank-0 exception:\n{err_s}", flush=True)
                        obj = [None, [], err_s]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if obj[2] is not None:
                    raise RuntimeError(f"select_bwd_impl failed on rank 0:\n{obj[2]}")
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
        if device.type == "cuda":
            MK.get_mtp_kernels()

        total_steps = max(1, stream.n // B)
        mcfg = build_model_config(args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

        surf_specials = (
            *ctok.special_tokens.values(),
            *getattr(ctok, "system_bodies", {}).values(),
            ctok.bos_id,
            ctok.eos_id,
        )
        if isinstance(getattr(LEX, "_META_CACHE", None), dict):
            LEX._META_CACHE.clear()
        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        if device.type == "cuda":
            if not CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device):
                raise RuntimeError("CK.verify_dense_bf16_ce self-test failed")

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

        mtp_opt = _make_mtp_opt()
        fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
        ce_chunk_eff = min(int(args.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=1, alloc_wgrad=False, alloc_z_cat=False,
            shared_buf_bf16=ce_ws.buf_bf16, alloc_gz_cat=True,
        )
        head_works: list = []
        mtp_works: list = []

        w_tc_shell = 0.36
        w_reply = 0.28
        anneal_min = 0.15
        w_dead_np = np.array([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        w_ctx_np = np.array([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=np.float32)
        w_src_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=np.float32)
        w_synth_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        w_synth_np[6] = 1.0
        w_copy_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
        mtp_prep_ws = MK.StepMTPPrepWorkspace(
            n_micro=n_micro,
            micro=micro,
            seq_len=T,
            mtp_cap_micro=mtp_cap_micro,
            phi_lut_gpu=phi_lut_gpu,
            conj_cat_lut=conj_cat_lut,
            mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id,
            device=device,
        )

        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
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
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            if _mtp_buf_dirty[0]:
                mtp_flat_buf.zero_()
                _mtp_buf_dirty[0] = False
            if mtp_active:
                _mtp_buf_dirty[0] = True
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            head_works.clear()
            mtp_works.clear()
            ce_ws.reset_step_stats()
            mtp_ws.release_step_buffers()

            W_det = opt.head_act.detach() if mtp_active else None
            e_step_all = None
            emb_stride_step = 0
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
                    if do_m2 or do_m3:
                        h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(
                            h, idx2 if do_m2 else None, idx3 if do_m3 else None, True
                        )
                    else:
                        h_for_ce, h2_in, h3_in = h, None, None

                    loss_m = CK.FusedDenseBF16CE.apply(
                        h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                        (opt.g_head_sh if is_last else None),
                        (head_works if is_last else None),
                        None,
                        conj_m, beta_conj_cur, True, 0.0,
                        (m_i > 0), is_last, True, 0, True,
                    )

                    if do_m2 or do_m3:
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
                            torch.autograd.backward((loss_m, loss_mtp), ce_ws.one_pair)
                        else:
                            tot_m = loss_m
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
                            tot_m.backward()
                    else:
                        torch.autograd.backward((loss_m,), ce_ws.one_single)
            finally:
                LEX.finish_step_embed_grad()

            loss_step, args_nll_t = ce_ws.read_and_reset_step_stats()

            mtp_work = mtp_works[0] if mtp_works else None
            if mtp_work is None and mtp_active and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            st = opt.step(
                lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    fused_mtp_opt.clip_and_step(mtp_lr, zero_grad_after_step=True)
                    _mtp_buf_dirty[0] = False

            return loss_step, args_nll_t, lr_cur / max(1e-12, peak_lr), st

        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            torch.cuda.synchronize()
            del b_ids, b_cats
            model.init_weights(args.seed)
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            if hasattr(model, "mark_weights_dirty"):
                model.mark_weights_dirty()
            mtp_mod.init_weights(args.seed)
            mtp_mod.head2._bf16_ver = None
            mtp_mod.head3._bf16_ver = None
            mtp_opt = _make_mtp_opt()
            fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
            mtp_flat_buf.zero_()
            _mtp_buf_dirty[0] = False
            opt.reset_from_model()
            opt.zero_grads()
        compile_s = round(time.perf_counter() - t_comp0, 2)

        torch.manual_seed(133700 + args.seed * 100 + rank)
        np.random.seed(133700 + args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
        if not is_smoke_lane:
            _bpath = os.path.join(HERE, "budget.json")
            if os.path.isfile(_bpath):
                try:
                    with open(_bpath, "r", encoding="utf-8") as _bf:
                        is_smoke_lane = bool(json.load(_bf).get("smoke", False))
                except Exception:
                    is_smoke_lane = False
        if is_smoke_lane:
            hard_wall_s = 395.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        eff_reserve_s = min(20.0, float(args.wall_reserve_s)) if is_smoke_lane else float(args.wall_reserve_s)
        wall_stop_s = max(30.0, hard_wall_s - eff_reserve_s)

        pc = model.param_counts()
        tok_step = B * T
        plan_err_box = [None]
        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                plan = {
                    "variant": "v1_130m",
                    "frac": float(args.frac),
                    "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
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
                    "wsd_decay": 0.78,
                    "min_lr_frac": 0.015,
                    "seed": args.seed,
                    "lr_mult": args.lr_mult,
                    "kernel_set": kernel_set,
                    "attn_kernel_set": inkling_attn_fused.KERNEL_SET,
                    "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)
                logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
            except BaseException:
                err_s = traceback.format_exc()
                print(f"[plan_init] rank-0 exception:\n{err_s}", flush=True)
                plan_err_box = [err_s]
        if use_ddp and world > 1:
            dist.broadcast_object_list(plan_err_box, src=0)
        if plan_err_box[0] is not None:
            raise RuntimeError(f"plan_init failed on rank 0:\n{plan_err_box[0]}")

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        parity_losses = []
        step_wall_ms = []
        t_log = time.perf_counter()
        n_log = 0
        if device.type == "cpu":
            step_cap = min(total_steps, 2)
        elif is_smoke_lane:
            step_cap = min(total_steps, 8)
        else:
            step_cap = min(total_steps, 200)

        while step < step_cap:
            ids_bl, cats_bl = loader.next(device)
            t_s0 = time.perf_counter()
            clock.start()
            loss, args_nll_t, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            go = clock.stop()
            step_wall_ms.append((time.perf_counter() - t_s0) * 1000.0)
            step += 1
            losses.append(loss)
            if step <= 200:
                parity_losses.append(loss.detach())
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == step_cap or not go:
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
            if step >= step_cap:
                stop_reason = "bench_steps_cap"
                break
            if (is_smoke_lane and step % 2 == 0) or step % 10 == 0:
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

        if parity_losses:
            p_vals = [round(float(x), 6) for x in torch.stack(parity_losses).float().cpu().tolist()]
        else:
            p_vals = []
        med_step_ms_post20 = 0.0
        if len(step_wall_ms) > 20:
            t_arr = torch.tensor(step_wall_ms[20:], dtype=torch.float64, device=device)
            if use_ddp and dist.is_initialized() and world > 1:
                dist.all_reduce(t_arr, op=dist.ReduceOp.MAX)
            med_step_ms_post20 = round(float(t_arr.median().item()), 3)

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
            "med_step_ms_post20": med_step_ms_post20,
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)

        # Free 130M GPU state completely before running the Live 1.2B (`gd_a2 + host sac_full + A4`) ABBA suite
        surf_rows_cpu = surf_rows_all.detach().cpu().clone()
        del model, opt, mtp_mod, mtp_opt, fused_mtp_opt, mtp_params, mtp_flat_buf, mtp_flat_views
        del ce_ws, mtp_ws, mtp_prep_ws, surf_rows_all, parity_losses, losses
        gc.collect()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        live12b_report = None
        if device.type == "cuda" or os.environ.get("A7_CPU_BENCH_TEST") == "1":
            live12b_report = A7B.run_live_1p2b_gda2_sacfull_a4_suite(
                ctok=ctok,
                stream=stream,
                surf_rows_all=surf_rows_cpu,
                phi_lut_gpu=phi_lut_gpu,
                has_conj_vocab=has_conj_vocab,
                eos_id=eos_id,
                device=device,
                rank=rank,
                world=world,
                mtp_cls=ToolCallMTPAdapter,
                step_wsd_fn=step_wsd_schedule,
                aux_sched_fn=compute_aux_schedules,
                loader_cls=InklingLoader,
                smoke_mode=bool(is_smoke_lane),
                t_proc0=t_proc0,
                hard_wall_s=hard_wall_s,
                cpu_test_geom=(device.type == "cpu"),
            )
            if rank == 0 and live12b_report is not None:
                try:
                    with open(os.path.join(args.out, "a7_live12b_a4_report.json"), "w", encoding="utf-8") as rf:
                        json.dump(live12b_report, rf, indent=2)
                except BaseException:
                    traceback.print_exc()

        if rank == 0:
            try:
                if p_vals:
                    p_summary = {
                        "n": len(p_vals),
                        "s1": p_vals[0],
                        "s2": p_vals[1] if len(p_vals) >= 2 else None,
                        "s3": p_vals[2] if len(p_vals) >= 3 else None,
                        "s50": p_vals[49] if len(p_vals) >= 50 else None,
                        "s100": p_vals[99] if len(p_vals) >= 100 else None,
                        "s150": p_vals[149] if len(p_vals) >= 150 else None,
                        "s200": p_vals[199] if len(p_vals) >= 200 else None,
                        "med_step_ms_post20": med_step_ms_post20,
                    }
                    print("PARITY200_SUMMARY", json.dumps(p_summary), flush=True)
                    print("PARITY200_CURVE", json.dumps(p_vals), flush=True)
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
                if live12b_report is not None:
                    print("===== A7 Gen-17 LIVE-1.2B (gd_a2 + host_sac_full + A4) FINAL REPORT =====", flush=True)
                    print("A7_LIVE12B_REPORT", json.dumps(live12b_report), flush=True)
                    print("===== END A7 Gen-17 LIVE-1.2B FINAL REPORT =====", flush=True)
            except BaseException:
                traceback.print_exc()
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
            try:
                shutil.rmtree(tmp_store_dir, ignore_errors=True)
            except BaseException:
                traceback.print_exc()
            tmp_store_dir = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    finally:
        if sys.exc_info()[0] is not None:
            print(f"[rank {rank}] UNCAUGHT EXCEPTION in train.py:", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None


if __name__ == "__main__":
    main()
