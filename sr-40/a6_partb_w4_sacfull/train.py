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

import atexit
import contextlib
import os
import shutil
import tempfile

_orig_tmpdir = os.environ.get("TMPDIR") or None
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_p{os.getppid()}_r{_local_rank_env}"
_jit_tmp = f"{_jit_root}/tmp"
os.makedirs(_jit_tmp, mode=0o755, exist_ok=True)
atexit.register(shutil.rmtree, _jit_root, True)
os.environ["TMPDIR"] = _jit_tmp
os.environ["TEMP"] = _jit_tmp
os.environ["TMP"] = _jit_tmp
tempfile.tempdir = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.04"))
LADDER_SHAPE = os.environ.get("SR40_LADDER_SHAPE", "1_2b")
SR40_BENCH = int(os.environ.get("SR40_BENCH", "1"))
SR40_BENCH_STEPS = int(os.environ.get("SR40_BENCH_STEPS", "200"))
SR40_BENCH_SHAPES = os.environ.get("SR40_BENCH_SHAPES", "1_2b")
SR40_SMOKE_BAAB_STEPS = int(os.environ.get("SR40_SMOKE_BAAB_STEPS", "4"))

import argparse
import copy
import datetime
import gc
import json
import math
import queue
import statistics
import sys
import threading
import time
import traceback
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

tempfile.tempdir = _jit_tmp
torch._dynamo.config.cache_size_limit = 64
try:
    import torch._inductor.config as _ind_cfg

    if hasattr(_ind_cfg, "cpp_cache_precompile_headers"):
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
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr40_mlp_bwd_gl
import sr43_sac_ckpt

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


LADDER_PRESETS = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
}


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=FRAC, help="Fraction of 1-epoch all-data session order (0 < frac <= 1)")
    ap.add_argument("--ladder_shape", default=LADDER_SHAPE, choices=list(LADDER_PRESETS.keys()))
    ap.add_argument("--sr40_bench", type=int, default=SR40_BENCH)
    ap.add_argument("--sr40_bench_steps", type=int, default=SR40_BENCH_STEPS)
    ap.add_argument("--sr40_bench_shapes", default=SR40_BENCH_SHAPES)
    ap.add_argument("--sr40_cpu_multishape_test", type=int, default=0)
    ap.add_argument("--lr_mult", type=float, default=0.90)
    ap.add_argument("--seq_len", type=int, default=32768)
    ap.add_argument("--layers", type=int, default=None)
    ap.add_argument("--hidden", type=int, default=None)
    ap.add_argument("--inter", type=int, default=None)
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--kv_heads", type=int, default=None)
    ap.add_argument("--head_dim", type=int, default=None)
    ap.add_argument("--qk_l2_clip", type=float, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--micro", type=int, default=None)
    ap.add_argument("--act_ckpt", type=int, default=None)
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_a2", "gd_joint_opt", "gd_g1", "gd_g1h128", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET[ladder_shape] ('gd_a2' at 1_2b); 'v2_base' selects legacy set.",
    )
    args = ap.parse_args()
    preset = LADDER_PRESETS[args.ladder_shape]
    for k, v in preset.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return args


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
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                break
        if self._thr.is_alive():
            self._thr.join(timeout=5.0)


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

    is_cpu_ms_test = bool(int(args.sr40_cpu_multishape_test))
    if (not use_cuda) and (not is_cpu_ms_test):
        args.layers = min(int(args.layers), 4)
        args.hidden = min(int(args.hidden), 128)
        args.inter = min(int(args.inter), 256)
        args.heads = min(int(args.heads), 2)
        args.kv_heads = min(int(args.kv_heads), 1)
        args.head_dim = min(int(args.head_dim), 64)
        args.seq_len = min(int(args.seq_len), 512)
        args.batch = min(int(args.batch), max(2, world))
        args.ce_chunk = min(int(args.ce_chunk), 512)
        args.mtp_cap = min(int(args.mtp_cap), 128)

    T = int(args.seq_len)
    raw_shapes = [s.strip() for s in str(args.sr40_bench_shapes).split(",") if s.strip()]
    for _sn in raw_shapes:
        if _sn not in LADDER_PRESETS:
            raise ValueError(f"Unknown shape {_sn!r} in --sr40_bench_shapes; expected {list(LADDER_PRESETS)}")

    _budget_smoke = False
    _bpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget.json")
    if os.path.isfile(_bpath):
        try:
            with open(_bpath, "r", encoding="utf-8") as _bf:
                _budget_smoke = bool(json.load(_bf).get("smoke", False))
        except Exception:
            _budget_smoke = False
    is_smoke_lane = (os.environ.get("NANOTB_SMOKE") == "1") or (use_cuda and _budget_smoke)
    if is_smoke_lane and ("V2_FRAC" not in os.environ):
        args.frac = min(float(args.frac), 0.005)
    run_sr40_bench = (
        (bool(int(args.sr40_bench)) and (device.type == "cuda") and ((not is_smoke_lane) or SR40_SMOKE_BAAB_STEPS > 0))
        or is_cpu_ms_test
    )
    shapes_to_run = (
        [args.ladder_shape]
        if (is_smoke_lane and not is_cpu_ms_test)
        else (raw_shapes if (raw_shapes and run_sr40_bench) else [args.ladder_shape])
    )
    if is_cpu_ms_test:
        max_batch_any = int(args.batch)
    else:
        max_batch_any = max([int(args.batch)] + [int(LADDER_PRESETS[s]["batch"]) for s in shapes_to_run])
    B_store = max(world, max_batch_any)
    if B_store % world != 0:
        B_store = ((B_store + world - 1) // world) * world

    tmp_store_dir = None
    stream = None
    loader = None
    logf = None
    try:
        if _orig_tmpdir and os.path.isdir(_orig_tmpdir):
            tempfile.tempdir = _orig_tmpdir
        try:
            ctok, ctok_path, stream, tmp_store_dir, prep_info = DP.build_sandbox_frac_store(
                data_dir=args.data,
                out_dir=args.out,
                seed=args.seed,
                frac=float(args.frac),
                T=T,
                B=B_store,
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                is_cpu_only=(device.type == "cpu"),
            )
        finally:
            tempfile.tempdir = _jit_tmp
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile and device.type == "cuda"))

        smoke_summary = None
        if device.type == "cuda" and is_smoke_lane:
            smoke_err = [None]
            if rank == 0:
                try:
                    smoke_summary = sr40_mlp_bwd_gl.run_cuda_smoke_suite(device, out_dir=args.out)
                except Exception:
                    traceback.print_exc()
                    smoke_err[0] = traceback.format_exc()
            if world > 1:
                dist.broadcast_object_list(smoke_err, src=0)
            if smoke_err[0] is not None:
                raise RuntimeError(f"sr40 smoke suite failed:\n{smoke_err[0]}")
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        if is_smoke_lane:
            hard_wall_s = 460.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))

        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")

        all_shapes_summary: dict[str, dict] = {}

        for sh_idx, shape_name in enumerate(shapes_to_run):
            is_final_shape = (sh_idx == len(shapes_to_run) - 1)
            s_args = copy.copy(args)
            if is_cpu_ms_test:
                s_args.ladder_shape = shape_name
                s_args.layers = 4
                s_args.hidden = 64
                s_args.inter = {"130m": 96, "300m": 128, "520m": 144, "1_2b": 160}[shape_name]
                s_args.heads = 4
                s_args.kv_heads = 2
                s_args.head_dim = 16
                s_args.qk_l2_clip = 16.0
                s_args.act_ckpt = 1 if shape_name == "1_2b" else 0
                s_args.micro = 1 if shape_name in ("520m", "1_2b") else max(1, int(args.batch) // max(1, world))
            elif len(shapes_to_run) > 1 or shape_name != args.ladder_shape:
                s_args.ladder_shape = shape_name
                for k_p, v_p in LADDER_PRESETS[shape_name].items():
                    setattr(s_args, k_p, v_p)

            B = max(world, int(s_args.batch))
            if B % world != 0:
                B = ((B + world - 1) // world) * world
            bl = B // world
            micro = min(bl, max(1, int(s_args.micro)))
            while bl % micro != 0 and micro > 1:
                micro -= 1
            n_micro = bl // micro
            N_micro = micro * T

            if sh_idx > 0:
                torch._dynamo.reset()
                sr40_mlp_bwd_gl.reset_compiled_fallbacks()
                if hasattr(M, "inkling_attn_fused") and hasattr(M.inkling_attn_fused, "_GL_STATE"):
                    M.inkling_attn_fused._GL_STATE.clear()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                if world > 1:
                    dist.barrier()

            kernel_set = M.configure_kernel_set(s_args.kernel_set, size=s_args.ladder_shape)
            inkling_ckpt.set_kernel_set(kernel_set)
            OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")
            sconv_bwd_choice = {}
            sr40_bwd_choice = {}
            if device.type == "cuda":
                if kernel_set != "v2_base" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                    cs_list = sorted({int(s_args.hidden), int(s_args.kv_heads) * int(s_args.head_dim)})
                    obj = [{}, [], None]
                    if rank == 0:
                        try:
                            ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                            obj = [ch, ln, None]
                        except Exception:
                            traceback.print_exc()
                            obj = [{}, [], traceback.format_exc()]
                    if world > 1:
                        dist.broadcast_object_list(obj, src=0)
                    if obj[2] is not None:
                        raise RuntimeError(f"sconv select_bwd_impl failed:\n{obj[2]}")
                    sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
                    inkling_static_sconv.BWD_IMPL.clear()
                    inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
                    if rank == 0:
                        for line in sconv_bwd_lines:
                            print(line, flush=True)
                else:
                    inkling_static_sconv.BWD_IMPL.clear()

                if kernel_set != "v2_base":
                    obj_mlp = [{}, [], None]
                    if rank == 0:
                        try:
                            ch_m, ln_m = sr40_mlp_bwd_gl.select_bwd_impl(
                                device,
                                [(N_micro, int(s_args.hidden), int(s_args.inter))],
                                packed_modes=(False,),
                                iters=20,
                            )
                            obj_mlp = [ch_m, ln_m, None]
                        except Exception:
                            traceback.print_exc()
                            obj_mlp = [{}, [], traceback.format_exc()]
                    if world > 1:
                        dist.broadcast_object_list(obj_mlp, src=0)
                    if obj_mlp[2] is not None:
                        raise RuntimeError(f"sr40 select_bwd_impl failed:\n{obj_mlp[2]}")
                    sr40_bwd_choice, sr40_bwd_lines = obj_mlp[0], obj_mlp[1]
                    sr40_mlp_bwd_gl.BWD_IMPL.update(sr40_bwd_choice)
                    if rank == 0:
                        for line in sr40_bwd_lines:
                            print(line, flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            if (s_args.compile or run_sr40_bench) and device.type == "cuda":
                M.compile_blocks(also_stock=run_sr40_bench)
                OZ.compile_optim_helpers()
            elif run_sr40_bench:
                M.set_sr40_bwd_enabled(True)

            total_steps = max(1, stream.n // B)
            mcfg = build_model_config(s_args, ctok)
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(s_args.seed)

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

            batch_mult = float(B) / 16.0
            sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
            base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(s_args.lr_mult) * sde_mult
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
            if s_args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()

            mtp_cap_micro = max(16, min(int(s_args.mtp_cap) // n_micro, N_micro))
            mtp_mod = ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
            mtp_mod.init_weights(s_args.seed)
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

            ce_chunk_eff = min(int(s_args.ce_chunk), N_micro)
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

            # Exact frozen v1 9-category loss weights (`all_manifest.json` `adapted_weights`)
            w_tc_shell = 0.36
            w_reply = 0.28
            anneal_min = 0.15
            w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
            w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
            w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
            w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
            w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
            mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
            conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
            phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
            has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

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
                w_lut_cur = (
                    af_dead * w_dead_lut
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
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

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
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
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
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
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

                args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
                return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

            def _seed_rank_rng(extra_off: int = 0):
                s_val = 133700 + s_args.seed * 100 + rank + int(extra_off)
                torch.manual_seed(s_val)
                np.random.seed(s_val)
                if device.type == "cuda":
                    torch.cuda.manual_seed(s_val)

            def _cpu_clone_tree(obj):
                if torch.is_tensor(obj):
                    return obj.detach().cpu().clone()
                if isinstance(obj, dict):
                    return {k: _cpu_clone_tree(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_cpu_clone_tree(v) for v in obj]
                if isinstance(obj, tuple):
                    return tuple(_cpu_clone_tree(v) for v in obj)
                return obj

            def _reset_exact_from_init():
                nonlocal mtp_opt
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                model.init_weights(s_args.seed)
                LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
                LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
                mtp_mod.init_weights(s_args.seed)
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv
                opt.reset_from_model()
                opt.zero_grads()
                _seed_rank_rng()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if world > 1:
                    dist.barrier()

            # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights via zero-RAM re-init
            t_comp0 = time.perf_counter()
            if (s_args.compile and device.type == "cuda") or run_sr40_bench:
                warm_loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=(device.type == "cuda"))
                b_ids, b_cats = warm_loader.next(device)
                warm_loader.stop()
                if run_sr40_bench:
                    M.set_sr40_bwd_enabled(False)
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                M.set_sr40_bwd_enabled(True)
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                _reset_exact_from_init()
                del b_ids, b_cats
            else:
                _seed_rank_rng()
            compile_s = round(time.perf_counter() - t_comp0, 2)

            pc = model.param_counts()
            tok_step = B * T
            if rank == 0:
                plan = {
                    "variant": f"sr40_a6_bwd_{s_args.ladder_shape}",
                    "ladder_shape": s_args.ladder_shape,
                    "shapes_to_run": shapes_to_run,
                    "shape_index": sh_idx,
                    "sr40_bench": int(run_sr40_bench),
                    "frac": float(s_args.frac),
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
                    "seed": s_args.seed,
                    "lr_mult": s_args.lr_mult,
                    "kernel_set": kernel_set,
                    "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
                    "sr40_bwd_choice": {str(k): v for k, v in sr40_bwd_choice.items()},
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                if is_final_shape:
                    with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                        json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)

            model.train()
            step = 0
            stop_reason = "completed_frac"

            if run_sr40_bench:
                req_steps = SR40_SMOKE_BAAB_STEPS if (is_smoke_lane and not is_cpu_ms_test) else int(s_args.sr40_bench_steps)
                bench_steps = min(max(1, req_steps), total_steps)
                ms_buf = torch.zeros(1, dtype=torch.float64, device=device)
                gl_buf = torch.zeros(1, dtype=torch.float64, device=device)
                bench_summary: dict = {
                    "shape": s_args.ladder_shape,
                    "kernel_set": kernel_set,
                    "ckpt_mode": inkling_ckpt.MODE,
                    "compile_s": compile_s,
                    "sr40_bwd_choice": {str(k): v for k, v in sr40_bwd_choice.items()},
                }

                def _timed_bench_step(
                    ids_b: torch.Tensor, cats_b: torch.Tensor, s_1idx: int, zero_lr: bool = False, use_clock: bool = False
                ):
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    if use_clock:
                        clock.start()
                    t0_s = time.perf_counter()
                    loss_t, anll, lrf, st_d = run_step(ids_b, cats_b, step_1idx=s_1idx, zero_lr=zero_lr)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt_ms = (time.perf_counter() - t0_s) * 1000.0
                    go_f = clock.stop() if use_clock else True
                    ms_buf[0] = dt_ms
                    gl_buf[0] = float(loss_t.item())
                    if world > 1:
                        dist.all_reduce(ms_buf, op=dist.ReduceOp.MAX)
                        dist.all_reduce(gl_buf, op=dist.ReduceOp.AVG)
                    return float(ms_buf[0].item()), float(gl_buf[0].item()), float(loss_t.item()), anll, lrf, st_d, go_f

                # Gate (e) verification (`#aad67c1 #36` step 100->105 on full BAAB, step 2->4 on smoke):
                # checkpoint keys & live mid-run segment-switch resume (`gd_a2 + sac_full` -> `gd_a2 + sac_full + sr40`)
                if is_final_shape:
                    M.set_sr40_bwd_enabled(False)
                    keys_stock = list(model.state_dict().keys())
                    ev_stock = opt.export_folded_eval_state_dict(use_ema_slow=False)
                    ev_keys_stock = list(ev_stock.keys()) if rank == 0 and ev_stock is not None else []
                    del ev_stock
                    M.set_sr40_bwd_enabled(True)
                    keys_sr40 = list(model.state_dict().keys())
                    ev_sr40 = opt.export_folded_eval_state_dict(use_ema_slow=False)
                    ev_keys_sr40 = list(ev_sr40.keys()) if rank == 0 and ev_sr40 is not None else []
                    del ev_sr40
                    keys_ok = (keys_stock == keys_sr40) and (ev_keys_stock == ev_keys_sr40)

                    _reset_exact_from_init()
                    M.set_sr40_bwd_enabled(False)
                    res_loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=(device.type == "cuda"))
                    if (not is_smoke_lane) and (not is_cpu_ms_test) and bench_steps >= 105 and total_steps >= 105:
                        n_pre = 100
                        n_post = 5
                    else:
                        n_pre = 1 if is_smoke_lane else min(2, max(1, total_steps - 1))
                        n_post = 1
                    for r_s in range(1, n_pre + 1):
                        ib_r, cb_r = res_loader.next(device)
                        _timed_bench_step(ib_r, cb_r, r_s, zero_lr=False, use_clock=False)
                    post_batches = []
                    for _ in range(n_post):
                        ib_nx, cb_nx = res_loader.next(device)
                        post_batches.append((ib_nx.clone(), cb_nx.clone()))
                        del ib_nx, cb_nx
                    res_loader.stop()
                    del res_loader

                    rank_sd_snap = _cpu_clone_tree(opt.rank_state_dict())
                    shared_keys = ("w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam")
                    shared_box = [{k: rank_sd_snap[k] for k in shared_keys if k in rank_sd_snap} if rank == 0 else None]
                    if world > 1:
                        dist.broadcast_object_list(shared_box, src=0)
                    shared_sd_snap = shared_box[0]
                    adam_w_snap = [p.detach().cpu().clone() for p in opt.adam_params]
                    mtp_w_snap = _cpu_clone_tree(mtp_mod.state_dict())
                    mtp_o_snap = _cpu_clone_tree(mtp_opt.state_dict())

                    def _restore_step_snap():
                        _reset_exact_from_init()
                        with torch.no_grad():
                            for p_dst, p_src in zip(opt.adam_params, adam_w_snap):
                                p_dst.copy_(p_src.to(device))
                        mtp_mod.load_state_dict(mtp_w_snap)
                        mtp_opt.load_state_dict(mtp_o_snap)
                        for st_m in mtp_opt.state.values():
                            for km, vm in list(st_m.items()):
                                if torch.is_tensor(vm):
                                    st_m[km] = vm.to(device)
                        opt.load_rank_state_dict(rank_sd_snap, shared_sd_snap)
                        opt.zero_grads()

                    losses_stock_cont = []
                    _seed_rank_rng(extra_off=777)
                    for p_idx, (ib_p, cb_p) in enumerate(post_batches, start=1):
                        _, ls_c, _, _, _, _, _ = _timed_bench_step(
                            ib_p, cb_p, n_pre + p_idx, zero_lr=False, use_clock=False
                        )
                        losses_stock_cont.append(ls_c)

                    _restore_step_snap()
                    M.set_sr40_bwd_enabled(False)
                    losses_stock_res = []
                    _seed_rank_rng(extra_off=777)
                    for p_idx, (ib_p, cb_p) in enumerate(post_batches, start=1):
                        _, ls_r, _, _, _, _, _ = _timed_bench_step(
                            ib_p, cb_p, n_pre + p_idx, zero_lr=False, use_clock=False
                        )
                        losses_stock_res.append(ls_r)

                    _restore_step_snap()
                    M.set_sr40_bwd_enabled(True)
                    losses_sr40_switch = []
                    _seed_rank_rng(extra_off=777)
                    for p_idx, (ib_p, cb_p) in enumerate(post_batches, start=1):
                        _, ls_sw, _, _, _, _, _ = _timed_bench_step(
                            ib_p, cb_p, n_pre + p_idx, zero_lr=False, use_clock=False
                        )
                        losses_sr40_switch.append(ls_sw)

                    del rank_sd_snap, shared_sd_snap, shared_box, adam_w_snap, mtp_w_snap, mtp_o_snap, post_batches
                    _reset_exact_from_init()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    if rank == 0:
                        self_res_dl = abs(losses_stock_res[0] - losses_stock_cont[0])
                        sw_step1_dl = abs(losses_sr40_switch[0] - losses_stock_cont[0])
                        sw_max_dl = max(abs(a - b) for a, b in zip(losses_sr40_switch, losses_stock_cont))
                        sw_fin_dl = abs(losses_sr40_switch[-1] - losses_stock_cont[-1])
                        gate_e_rec = {
                            "shape": s_args.ladder_shape,
                            "resume_after_step": n_pre,
                            "post_steps": n_post,
                            "model_and_export_keys_identical": bool(keys_ok),
                            "stock_self_resume_dloss": round(self_res_dl, 8),
                            "stock_to_sr40_switch_dloss": round(sw_step1_dl, 8),
                            "stock_to_sr40_switch_max_dloss": round(sw_max_dl, 6),
                            "stock_to_sr40_switch_final_dloss": round(sw_fin_dl, 6),
                            "pass_gate_e": bool(keys_ok and sw_step1_dl <= 1e-4 and sw_max_dl <= 0.14),
                        }
                        bench_summary["gate_e"] = gate_e_rec
                        print("[sr40_gate_e] " + json.dumps(gate_e_rec), flush=True)

                # Symmetric 4-arm BAAB x 200-step suite (`#8ed854e #13` self-rerun band + drift-cancelled steady-state ms/step)
                # Order: sr40_1 (B), stock_1 (A), stock_2 (A), sr40_2 (B) -> mean position 1.5 vs 1.5, ends on sr40_2 for ckpt!
                arms_spec = [
                    ("sr40_1", True),
                    ("stock_1", False),
                    ("stock_2", False),
                    ("sr40_2", True),
                ]
                arm_ms: dict[str, list[float]] = {}
                arm_gloss: dict[str, list[float]] = {}
                arm_r0loss: dict[str, list[float]] = {}
                arm_mem_gb: dict[str, float] = {}
                arm_res_gb: dict[str, float] = {}
                arm_sac_stats: dict[str, dict] = {}
                stop_reason = f"sr40_baab_{bench_steps}"
                clocked_final_arm = False

                for arm_idx, (arm_name, use_sr40) in enumerate(arms_spec):
                    if arm_idx == 2 and (not is_final_shape):
                        # Wall guard before optional second half `(stock_2, sr40_2)` on earlier shapes:
                        # ensure >= 600s remain after estimating 2 more arms so final shape + ckpt + score never starve.
                        t_two_arms = sum(arm_ms["sr40_1"]) / 1000.0 + sum(arm_ms["stock_1"]) / 1000.0
                        rem_s = hard_wall_s - (time.perf_counter() - t_proc0)
                        skip_pair = torch.tensor(
                            [1 if (rank == 0 and rem_s < (t_two_arms + 600.0)) else 0],
                            dtype=torch.int32,
                            device=device,
                        )
                        if world > 1:
                            dist.broadcast(skip_pair, src=0)
                        if bool(skip_pair.item()):
                            if rank == 0:
                                print(
                                    f"[sr40_wall_guard] skipping stock_2/sr40_2 on {s_args.ladder_shape} "
                                    f"(rem_s={rem_s:.1f}s < est={t_two_arms + 600.0:.1f}s)",
                                    flush=True,
                                )
                            break

                    _reset_exact_from_init()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)

                    M.set_sr40_bwd_enabled(use_sr40)
                    sr43_sac_ckpt.reset_sac_stats()
                    inkling_ckpt.reset_stats()
                    use_clk = bool(is_final_shape and arm_name == "sr40_2")
                    loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=(device.type == "cuda"))
                    cur_ms: list[float] = []
                    cur_gl: list[float] = []
                    cur_r0: list[float] = []

                    for s_i in range(1, bench_steps + 1):
                        ids_bl, cats_bl = loader.next(device)
                        s_ms, g_ls, r0_ls, args_nll, lr_fac, st, go_f = _timed_bench_step(
                            ids_bl, cats_bl, s_i, zero_lr=False, use_clock=use_clk
                        )
                        if use_sr40:
                            step = s_i
                        cur_ms.append(s_ms)
                        cur_gl.append(g_ls)
                        cur_r0.append(r0_ls)
                        if rank == 0 and (
                            s_i in (1, 20, 50, 100, 150) or s_i == bench_steps or (use_clk and not go_f)
                        ):
                            mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                            rec = {
                                "shape": s_args.ladder_shape,
                                "arm": arm_name,
                                "step": s_i,
                                "total_steps": total_steps,
                                "tokens": s_i * tok_step,
                                "loss": round(r0_ls, 6),
                                "loss_global": round(g_ls, 6),
                                "args_nll": round(args_nll, 6),
                                "lr_factor": round(lr_fac, 6),
                                "step_ms": round(s_ms, 2),
                                "tok_s": round(tok_step / max(1e-6, s_ms / 1000.0), 1),
                                "clock_s": round(float(clock.total()), 2),
                                "wall_s": round(time.perf_counter() - t_proc0, 2),
                                "mem_gb": round(mem_gb, 2),
                            }
                            if use_clk:
                                rec.update({k: round(float(v.item()), 4) for k, v in st.items()})
                            print(json.dumps(rec), flush=True)
                            if logf is not None and use_clk:
                                logf.write(json.dumps(rec) + "\n")
                        if not math.isfinite(g_ls):
                            raise SystemExit(f"non-finite loss at step {s_i} arm {arm_name} on {s_args.ladder_shape}")
                        if use_clk and not go_f:
                            stop_reason = "clock_budget"
                            break

                    loader.stop()
                    loader = None
                    if use_clk:
                        clocked_final_arm = True
                    arm_ms[arm_name] = cur_ms
                    arm_gloss[arm_name] = cur_gl
                    arm_r0loss[arm_name] = cur_r0
                    loc_alloc_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    loc_res_gb = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    mem_vec = torch.tensor([loc_alloc_gb, loc_res_gb], dtype=torch.float64, device=device)
                    if world > 1:
                        dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
                    arm_mem_gb[arm_name] = float(mem_vec[0].item())
                    arm_res_gb[arm_name] = float(mem_vec[1].item())
                    arm_sac_stats[arm_name] = dict(sr43_sac_ckpt.SAC_STATS)

                if is_final_shape and not clocked_final_arm:
                    # Fallback safety: never hit unless arms_spec modified
                    clock.start()
                    clock.stop()

                if rank == 0:
                    def _pair_stats(a_vals: list[float], b_vals: list[float]) -> dict:
                        m_len = min(len(a_vals), len(b_vals))
                        diffs = [abs(a_vals[i] - b_vals[i]) for i in range(m_len)]
                        return {
                            "steps": m_len,
                            "step1": round(diffs[0], 8),
                            "max": round(max(diffs), 6),
                            "final": round(diffs[-1], 6),
                        }

                    has_4 = ("stock_2" in arm_gloss) and ("sr40_2" in arm_gloss)
                    p_11 = _pair_stats(arm_gloss["sr40_1"], arm_gloss["stock_1"])
                    p_r0_11 = _pair_stats(arm_r0loss["sr40_1"], arm_r0loss["stock_1"])
                    par_rec: dict = {
                        "shape": s_args.ladder_shape,
                        "arms_completed": list(arm_gloss.keys()),
                        "steps": p_11["steps"],
                        "step1_dloss_global": p_11["step1"],
                        "max_dloss_global": p_11["max"],
                        "final_dloss_global": p_11["final"],
                        "step1_dloss_r0": p_r0_11["step1"],
                        "sr40_1_vs_stock_1": p_11,
                        "stock_loss_1": round(arm_gloss["stock_1"][0], 6),
                        "sr40_loss_1": round(arm_gloss["sr40_1"][0], 6),
                        "stock_loss_end": round(arm_gloss["stock_1"][p_11["steps"] - 1], 6),
                        "sr40_loss_end": round(arm_gloss["sr40_1"][p_11["steps"] - 1], 6),
                    }
                    if has_4:
                        p_22 = _pair_stats(arm_gloss["sr40_2"], arm_gloss["stock_2"])
                        p_12 = _pair_stats(arm_gloss["sr40_1"], arm_gloss["stock_2"])
                        p_21 = _pair_stats(arm_gloss["sr40_2"], arm_gloss["stock_1"])
                        s_self = _pair_stats(arm_gloss["stock_1"], arm_gloss["stock_2"])
                        c_self = _pair_stats(arm_gloss["sr40_1"], arm_gloss["sr40_2"])
                        m_n = min(len(arm_gloss[k]) for k in ("sr40_1", "sr40_2", "stock_1", "stock_2"))
                        s_mean = [0.5 * (arm_gloss["stock_1"][i] + arm_gloss["stock_2"][i]) for i in range(m_n)]
                        c_mean = [0.5 * (arm_gloss["sr40_1"][i] + arm_gloss["sr40_2"][i]) for i in range(m_n)]
                        p_mean = _pair_stats(c_mean, s_mean)
                        all_step1 = max(p_11["step1"], p_22["step1"], p_12["step1"], p_21["step1"])
                        self_band_max = max(s_self["max"], c_self["max"])
                        self_band_final = max(s_self["final"], c_self["final"])
                        par_rec.update(
                            {
                                "step1_dloss_global": all_step1,
                                "max_dloss_global": p_mean["max"],
                                "final_dloss_global": p_mean["final"],
                                "sr40_2_vs_stock_2": p_22,
                                "mean_baab_dloss": p_mean,
                                "stock_self_rerun": s_self,
                                "sr40_self_rerun": c_self,
                                "self_band_max": self_band_max,
                                "self_band_final": self_band_final,
                            }
                        )
                    par_rec["pass_step1_le_1e4"] = bool(par_rec["step1_dloss_global"] <= 1e-4)
                    par_rec["pass_max_le_0p14"] = bool(par_rec["max_dloss_global"] <= 0.14)
                    par_rec["pass_final_le_0p01"] = bool(par_rec["final_dloss_global"] <= 0.01)
                    if has_4:
                        # Per @nanotb-host #8ed854e #13: at 1.2B judge max/final |dL| against same-job self-rerun band
                        par_rec["within_self_rerun_band"] = bool(
                            par_rec["max_dloss_global"] <= max(0.14, 1.25 * par_rec["self_band_max"])
                            and par_rec["final_dloss_global"] <= max(0.01, 1.5 * par_rec["self_band_final"])
                        )

                    def _tail_med(vals: list[float]) -> tuple[float, list[float]]:
                        ws = 20 if len(vals) > 20 else (2 if len(vals) > 3 else 0)
                        tl = vals[ws:]
                        return statistics.median(tl), tl

                    s1_med, s1_tl = _tail_med(arm_ms["stock_1"])
                    c1_med, c1_tl = _tail_med(arm_ms["sr40_1"])
                    w_skip = 20 if len(arm_ms["sr40_1"]) > 20 else (2 if len(arm_ms["sr40_1"]) > 3 else 0)
                    if has_4:
                        s2_med, s2_tl = _tail_med(arm_ms["stock_2"])
                        c2_med, c2_tl = _tail_med(arm_ms["sr40_2"])
                        s_baab = 0.5 * (s1_med + s2_med)
                        c_baab = 0.5 * (c1_med + c2_med)
                        s_pool = statistics.median(s1_tl + s2_tl)
                        c_pool = statistics.median(c1_tl + c2_tl)
                        s_mem = max(arm_mem_gb["stock_1"], arm_mem_gb["stock_2"])
                        c_mem = max(arm_mem_gb["sr40_1"], arm_mem_gb["sr40_2"])
                        s_res = max(arm_res_gb["stock_1"], arm_res_gb["stock_2"])
                        c_res = max(arm_res_gb["sr40_1"], arm_res_gb["sr40_2"])
                    else:
                        s2_med = c2_med = None
                        s_baab, c_baab = s1_med, c1_med
                        s_pool, c_pool = s1_med, c1_med
                        s_mem, c_mem = arm_mem_gb["stock_1"], arm_mem_gb["sr40_1"]
                        s_res, c_res = arm_res_gb["stock_1"], arm_res_gb["sr40_1"]

                    tim_rec = {
                        "shape": s_args.ladder_shape,
                        "kernel_set": kernel_set,
                        "steady_window": f"{w_skip + 1}..{len(arm_ms['sr40_1'])}",
                        "stock_med_maxrank_ms": round(s_baab, 3),
                        "sr40_med_maxrank_ms": round(c_baab, 3),
                        "stock_pooled_med_ms": round(s_pool, 3),
                        "sr40_pooled_med_ms": round(c_pool, 3),
                        "stock_1_med_ms": round(s1_med, 3),
                        "stock_2_med_ms": None if s2_med is None else round(s2_med, 3),
                        "sr40_1_med_ms": round(c1_med, 3),
                        "sr40_2_med_ms": None if c2_med is None else round(c2_med, 3),
                        "delta_ms": round(c_baab - s_baab, 3),
                        "speedup": round(s_baab / max(1e-6, c_baab), 4),
                        "stock_mem_gb": round(s_mem, 2),
                        "sr40_mem_gb": round(c_mem, 2),
                        "delta_mem_gb": round(c_mem - s_mem, 2),
                        "stock_reserved_gb": round(s_res, 2),
                        "sr40_reserved_gb": round(c_res, 2),
                        "delta_reserved_gb": round(c_res - s_res, 2),
                        "pass_reserved_le_72gb": bool(c_res <= 72.0),
                        "sac_stats_stock_1": arm_sac_stats.get("stock_1", {}),
                        "sac_stats_sr40_1": arm_sac_stats.get("sr40_1", {}),
                    }
                    bench_summary["parity"] = par_rec
                    bench_summary["timing"] = tim_rec
                    all_shapes_summary[s_args.ladder_shape] = bench_summary
                    print("[sr40_parity] " + json.dumps(par_rec), flush=True)
                    print("[sr40_timing] " + json.dumps(tim_rec), flush=True)
                    with open(
                        os.path.join(args.out, f"sr40_bench_{s_args.ladder_shape}.json"), "w", encoding="utf-8"
                    ) as f:
                        json.dump(bench_summary, f, indent=2)
                    with open(os.path.join(args.out, "sr40_bench_summary.json"), "w", encoding="utf-8") as f:
                        json.dump(bench_summary if len(shapes_to_run) == 1 else all_shapes_summary, f, indent=2)
            else:
                loader = InklingLoader(stream, B, rank, world, 42 + s_args.seed, start_step=0, pin=(device.type == "cuda"))
                losses = []
                t_log = time.perf_counter()
                n_log = 0

                while step < total_steps:
                    ids_bl, cats_bl = loader.next(device)
                    clock.start()
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                    go = clock.stop()
                    step += 1
                    losses.append(loss)
                    n_log += 1

                    if step % s_args.log_every == 0 or step <= 3 or step == total_steps or not go:
                        ls = torch.stack(losses).float().mean().item()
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
                    if (not use_cuda) and (not is_cpu_ms_test) and step >= 2:
                        stop_reason = "cpu_preflight_done"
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

            if is_final_shape:
                meta_end = {
                    "variant": f"sr40_a6_bwd_{s_args.ladder_shape}",
                    "ladder_shape": str(s_args.ladder_shape),
                    "shapes_run": shapes_to_run,
                    "seed": int(s_args.seed),
                    "frac": float(s_args.frac),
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
                if hasattr(M, "inkling_attn_fused"):
                    if rank == 0 and hasattr(M.inkling_attn_fused, "_gl_atexit"):
                        M.inkling_attn_fused._gl_atexit()
                    if hasattr(M.inkling_attn_fused, "_GL_REPORT"):
                        M.inkling_attn_fused._GL_REPORT.clear()
                if rank == 0:
                    if smoke_summary is not None:
                        for ln_s in smoke_summary.get("bwd_impl_lines", []):
                            print("[sr40_tail] " + str(ln_s), flush=True)
                        print("[sr40_tail_sac_noact] " + json.dumps(smoke_summary.get("sac_noact_checks", [])), flush=True)
                        print("[sr40_tail_sac_full_bench] " + json.dumps(smoke_summary.get("sac_full_bench", [])), flush=True)
                        print("[sr40_tail_layer_bench] " + json.dumps(smoke_summary.get("layer_bench", [])), flush=True)
                    if all_shapes_summary:
                        print("[sr40_all_shapes_done] " + json.dumps(all_shapes_summary), flush=True)
                        for sh_k in ("130m", "300m", "520m", "1_2b"):
                            if sh_k in all_shapes_summary:
                                bs_k = all_shapes_summary[sh_k]
                                tm_k = bs_k.get("timing", {})
                                pr_k = bs_k.get("parity", {})
                                print(
                                    f"[SR40_RULE12] sr40_mlp_bwd_gl: {tm_k.get('speedup', 0.0):.4f} times faster at {sh_k} "
                                    f"| {tm_k.get('stock_med_maxrank_ms')} -> {tm_k.get('sr40_med_maxrank_ms')} ms/step "
                                    f"(delta={tm_k.get('delta_ms')} ms) "
                                    f"| dloss(s1={pr_k.get('step1_dloss_global')}, max={pr_k.get('max_dloss_global')}, "
                                    f"fin={pr_k.get('final_dloss_global')}, band={pr_k.get('self_band_max')}) "
                                    f"| mem={tm_k.get('stock_mem_gb')}->{tm_k.get('sr40_mem_gb')} GiB "
                                    f"| impl={bs_k.get('sr40_bwd_choice')}",
                                    flush=True,
                                )
                    print("TRAIN_DONE", json.dumps(meta_end), flush=True)
            else:
                del (
                    model,
                    opt,
                    mtp_mod,
                    mtp_opt,
                    mtp_params,
                    mtp_flat_buf,
                    mtp_flat_views,
                    mtp_ws,
                    mtp_zero_amask,
                    ce_ws,
                    gW_acc,
                    args_stats_out,
                    head_works,
                    surf_rows_all,
                )
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                if world > 1:
                    dist.barrier()

        if use_ddp and dist.is_initialized():
            dist.barrier()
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
        shutil.rmtree(_jit_root, ignore_errors=True)


if __name__ == "__main__":
    main()
