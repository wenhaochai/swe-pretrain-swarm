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
import gc
import os
import shutil
import tempfile

_orig_judge_tmp = os.environ.get("TMPDIR")
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_shared_tmp = f"/tmp/nanotb_tmp_{os.getuid()}"
_jit_root = f"/tmp/nanotb_a1_{os.getuid()}_p{os.getpid()}_r{_local_rank_env}"
os.makedirs(_shared_tmp, mode=0o755, exist_ok=True)
for _jit_sub in ("triton", "inductor", "torch_ext", "nv_cache"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
# Unconditionally override judge noexec TMPDIR/cache paths BEFORE importing torch/triton;
# _orig_judge_tmp is temporarily restored solely around DP.build_sandbox_frac_store for the 19 GiB NVMe mmap store.
os.environ["TMPDIR"] = _shared_tmp
os.environ["TEMP"] = _shared_tmp
os.environ["TMP"] = _shared_tmp
tempfile.tempdir = _shared_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ["CUDA_CACHE_PATH"] = f"{_jit_root}/nv_cache"
os.environ["NANOTB_A1_JIT_SET"] = "1"
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
atexit.register(shutil.rmtree, _jit_root, True)

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))
DEFAULT_SHAPE = os.environ.get("A1_SHAPE", "130m")
BENCH_STEP_CAP = int(os.environ.get("A1_STEP_CAP", "200"))
BENCH_AB_G1_REF = int(os.environ.get("A1_AB_G1_REF", "0"))
ALL3_AB_ENABLE = int(os.environ.get("A1_ALL3_AB", "1"))
ALL3_AB_STEPS = int(os.environ.get("A1_ALL3_AB_STEPS", "200"))
A1_RUN_VERIFY = int(os.environ.get("A1_RUN_VERIFY", "1"))

import argparse
import datetime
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

try:
    import torch._inductor.config as _ind_cfg
    _ind_cfg.cpp_cache_precompile_headers = False
    torch._dynamo.config.cache_size_limit = 64
    torch._dynamo.config.accumulated_cache_size_limit = 256
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
import a1_verify
import cuda_kernels as CK
import data_prep as DP
import inkling_attn_fused as IAF
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

SHAPE_PRESETS: dict[str, dict] = {
    "130m": dict(
        layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0,
    ),
    "300m": dict(
        layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0,
    ),
    "520m": dict(
        layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0,
    ),
    "1.2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=2.0 * math.sqrt(128.0), batch=32, micro=1, act_ckpt=1,
    ),
}

_ATEXIT_TIMING_LINES: list[str] = []


def _emit_timing(line: str) -> None:
    _ATEXIT_TIMING_LINES.append(line)
    print(line, flush=True)


def _atexit_timing() -> None:
    for ln in _ATEXIT_TIMING_LINES:
        print("[a1 timing summary] " + ln, flush=True)


atexit.register(_atexit_timing)


def parse():
    raw_argv = sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shape", default=DEFAULT_SHAPE, choices=["130m", "300m", "520m", "1.2b"])
    ap.add_argument("--step_cap", type=int, default=BENCH_STEP_CAP)
    ap.add_argument("--ab_g1_ref", type=int, default=BENCH_AB_G1_REF)
    ap.add_argument("--all3_ab", type=int, default=ALL3_AB_ENABLE)
    ap.add_argument("--all3_ab_steps", type=int, default=ALL3_AB_STEPS)
    ap.add_argument("--run_verify", type=int, default=A1_RUN_VERIFY)
    ap.add_argument("--ab_allow_cpu", type=int, default=0)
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
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET['130m'] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
    )
    args = ap.parse_args(raw_argv)
    # Apply ladder shape preset unless explicit dimension CLI overrides (e.g. CPU preflight --layers 2) were passed
    has_explicit_dims = any(
        a in raw_argv or any(a_raw.startswith(a + "=") for a_raw in raw_argv)
        for a in ("--layers", "--hidden", "--inter", "--heads", "--kv_heads", "--head_dim")
    )
    if "--shape" in raw_argv or (not has_explicit_dims and torch.cuda.is_available()):
        preset = SHAPE_PRESETS[str(args.shape).lower()]
        for k, v in preset.items():
            flag = "--" + k
            if not (flag in raw_argv or any(a_raw.startswith(flag + "=") for a_raw in raw_argv)):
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
    err_obj = [None]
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
        except Exception:
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            err_obj[0] = traceback.format_exc()
    if world > 1:
        dist.broadcast_object_list(err_obj, src=0)
    if err_obj[0] is not None:
        if dist.is_initialized():
            dist.destroy_process_group()
        raise RuntimeError(f"rank 0 save_submission_checkpoint failed:\n{err_obj[0]}")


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
        want_all3_ab = (
            int(args.all3_ab) == 1
            and int(args.all3_ab_steps) > 0
            and os.environ.get("NANOTB_SMOKE") != "1"
            and (device.type == "cuda" or int(args.ab_allow_cpu) == 1)
        )
        if _orig_judge_tmp and os.path.isdir(_orig_judge_tmp):
            os.environ["TMPDIR"] = _orig_judge_tmp
            tempfile.tempdir = _orig_judge_tmp
        try:
            ctok, ctok_path, stream, tmp_store_dir, prep_info = DP.build_sandbox_frac_store(
                data_dir=args.data,
                out_dir=args.out,
                seed=args.seed,
                frac=float(args.frac),
                T=T,
                B=(max(B, 32) if want_all3_ab else B),
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                is_cpu_only=(device.type == "cpu"),
            )
        finally:
            os.environ["TMPDIR"] = _shared_tmp
            os.environ["TEMP"] = _shared_tmp
            os.environ["TMP"] = _shared_tmp
            tempfile.tempdir = _shared_tmp
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        kernel_set = M.configure_kernel_set(args.kernel_set, size="130m")
        if kernel_set == "gd_joint_opt":
            IAF.configure_named_kernel_set("gd_a1")
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [{}, [], None]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln, None]
                    except Exception:
                        traceback.print_exc()
                        sys.stdout.flush()
                        sys.stderr.flush()
                        obj = [{}, [], traceback.format_exc()]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if obj[2] is not None:
                    if use_ddp and dist.is_initialized():
                        dist.destroy_process_group()
                    raise RuntimeError(f"rank 0 select_bwd_impl failed:\n{obj[2]}")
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
            if os.environ.get("NANOTB_SMOKE") == "1" or int(args.run_verify) == 1:
                smoke_err = [None]
                if rank == 0:
                    try:
                        a1_verify.run_smoke_checks(device, args.out)
                    except Exception:
                        traceback.print_exc()
                        sys.stdout.flush()
                        sys.stderr.flush()
                        smoke_err[0] = traceback.format_exc()
                if world > 1:
                    dist.broadcast_object_list(smoke_err, src=0)
                if smoke_err[0] is not None:
                    if use_ddp and dist.is_initialized():
                        dist.destroy_process_group()
                    raise RuntimeError(f"rank 0 a1_verify.run_smoke_checks failed:\n{smoke_err[0]}")
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()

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
        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
        model.surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        model.head_surface_rows = surf_rows_all
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

        if device.type == "cuda":
            CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg["hidden"], device)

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

        # Untimed Triton/Inductor compile warmup (`lr=0`), plus optional all-3-shape 4-arm ABBA before `clock.init()`
        is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
        run_ab_g1 = bool(int(args.ab_g1_ref)) and device.type == "cuda" and not is_smoke_lane and not want_all3_ab
        g1_ref_ms_list: list[float] | None = None
        g1_ref_ls_list: list[float] | None = None
        g1_ref_mem_gb: float = 0.0
        g1_ref_picked: list[str] = []

        t_comp0 = time.perf_counter()
        if want_all3_ab:
            import sr45_attn_dkv64 as DKV64

            def _to_cpu_tree(obj):
                if torch.is_tensor(obj):
                    return obj.detach().cpu().clone()
                if isinstance(obj, dict):
                    return {k: _to_cpu_tree(v) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_to_cpu_tree(v) for v in obj]
                if isinstance(obj, tuple):
                    return tuple(_to_cpu_tree(v) for v in obj)
                return obj

            def _to_dev_tree(obj, dev):
                if torch.is_tensor(obj):
                    return obj.to(dev)
                if isinstance(obj, dict):
                    return {k: _to_dev_tree(v, dev) for k, v in obj.items()}
                if isinstance(obj, list):
                    return [_to_dev_tree(v, dev) for v in obj]
                if isinstance(obj, tuple):
                    return tuple(_to_dev_tree(v, dev) for v in obj)
                return obj

            # Gate (e): verify checkpoint state_dict keys/shapes match G1 and step-2 -> step-4 resume is exact
            if args.compile and device.type == "cuda":
                warm0 = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                wb0_ids, wb0_cats = warm0.next(device)
                warm0.stop()
                init_sd0 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                init_mtp0 = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
                run_step(wb0_ids, wb0_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                model.load_state_dict({k: v.to(device) for k, v in init_sd0.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp0.items()})
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                opt.reset_from_model()
                opt.zero_grads()
                del init_sd0, init_mtp0, wb0_ids, wb0_cats

            init_sd_e = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_e = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            IAF.configure_named_kernel_set("gd_g1")
            folded_g1 = opt.export_folded_eval_state_dict(use_ema_slow=False)
            IAF.configure_named_kernel_set("gd_a1")
            folded_c = opt.export_folded_eval_state_dict(use_ema_slow=False)

            def _reset_outer_e():
                nonlocal mtp_opt
                model.load_state_dict({k: v.to(device) for k, v in init_sd_e.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_e.items()})
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv
                opt.reset_from_model()
                opt.zero_grads()
                if gW_acc is not None:
                    gW_acc.zero_()
                torch.manual_seed(133700 + args.seed * 100 + rank)
                np.random.seed(133700 + args.seed * 100 + rank)
                if device.type == "cuda":
                    torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

            _reset_outer_e()
            ge_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
            ge_batches = [ge_loader.next(device) for _ in range(4)]
            ge_loader.stop()
            ls_cont = []
            saved_rank_sd = None
            saved_shared_bcast = [None]
            saved_model_sd = None
            saved_mtp_sd = None
            saved_mtp_opt_sd = None
            saved_rng_cpu = None
            saved_rng_np = None
            saved_rng_cuda = None
            for s_e in range(4):
                l_e, _, _, _ = run_step(ge_batches[s_e][0], ge_batches[s_e][1], step_1idx=s_e + 1, zero_lr=False)
                ls_cont.append(l_e.detach())
                if s_e == 1:
                    saved_rank_sd = _to_cpu_tree(opt.rank_state_dict())
                    if rank == 0:
                        saved_shared_bcast[0] = {
                            k: saved_rank_sd[k]
                            for k in (
                                "w_act_tot", "head_act_pad", "adam_state",
                                "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
                            )
                        }
                    if world > 1:
                        dist.broadcast_object_list(saved_shared_bcast, src=0)
                    saved_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    saved_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
                    saved_mtp_opt_sd = _to_cpu_tree(mtp_opt.state_dict())
                    saved_rng_cpu = torch.get_rng_state()
                    saved_rng_np = np.random.get_state()
                    if device.type == "cuda":
                        saved_rng_cuda = torch.cuda.get_rng_state(device)

            _reset_outer_e()
            model.load_state_dict({k: v.to(device) for k, v in saved_model_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in saved_mtp_sd.items()})
            opt.load_rank_state_dict(saved_rank_sd, saved_shared_bcast[0])
            opt.zero_grads()
            mtp_opt.load_state_dict(_to_dev_tree(saved_mtp_opt_sd, device))
            torch.set_rng_state(saved_rng_cpu)
            np.random.set_state(saved_rng_np)
            if device.type == "cuda" and saved_rng_cuda is not None:
                torch.cuda.set_rng_state(saved_rng_cuda, device)
            ls_res = []
            for s_e in range(2, 4):
                l_e, _, _, _ = run_step(ge_batches[s_e][0], ge_batches[s_e][1], step_1idx=s_e + 1, zero_lr=False)
                ls_res.append(l_e.detach())

            # Also verify live checkpoint switch gd_g1 (steps 1..2) -> gd_a1 (steps 3..4)
            _reset_outer_e()
            IAF.configure_named_kernel_set("gd_g1")
            saved_g1_rank_sd = None
            saved_g1_shared_bcast = [None]
            saved_g1_model_sd = None
            saved_g1_mtp_sd = None
            saved_g1_mtp_opt_sd = None
            saved_g1_rng_cpu = None
            saved_g1_rng_np = None
            saved_g1_rng_cuda = None
            for s_e in range(2):
                run_step(ge_batches[s_e][0], ge_batches[s_e][1], step_1idx=s_e + 1, zero_lr=False)
                if s_e == 1:
                    saved_g1_rank_sd = _to_cpu_tree(opt.rank_state_dict())
                    if rank == 0:
                        saved_g1_shared_bcast[0] = {
                            k: saved_g1_rank_sd[k]
                            for k in (
                                "w_act_tot", "head_act_pad", "adam_state",
                                "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
                            )
                        }
                    if world > 1:
                        dist.broadcast_object_list(saved_g1_shared_bcast, src=0)
                    saved_g1_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    saved_g1_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
                    saved_g1_mtp_opt_sd = _to_cpu_tree(mtp_opt.state_dict())
                    saved_g1_rng_cpu = torch.get_rng_state()
                    saved_g1_rng_np = np.random.get_state()
                    if device.type == "cuda":
                        saved_g1_rng_cuda = torch.cuda.get_rng_state(device)
            _reset_outer_e()
            IAF.configure_named_kernel_set("gd_a1")
            model.load_state_dict({k: v.to(device) for k, v in saved_g1_model_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in saved_g1_mtp_sd.items()})
            opt.load_rank_state_dict(saved_g1_rank_sd, saved_g1_shared_bcast[0])
            opt.zero_grads()
            mtp_opt.load_state_dict(_to_dev_tree(saved_g1_mtp_opt_sd, device))
            torch.set_rng_state(saved_g1_rng_cpu)
            np.random.set_state(saved_g1_rng_np)
            if device.type == "cuda" and saved_g1_rng_cuda is not None:
                torch.cuda.set_rng_state(saved_g1_rng_cuda, device)
            ls_sw = []
            for s_e in range(2, 4):
                l_e, _, _, _ = run_step(ge_batches[s_e][0], ge_batches[s_e][1], step_1idx=s_e + 1, zero_lr=False)
                ls_sw.append(l_e.detach())
            del saved_g1_rank_sd, saved_g1_shared_bcast, saved_g1_model_sd, saved_g1_mtp_sd, saved_g1_mtp_opt_sd

            lc_t = torch.stack(ls_cont).float()
            lr_t = torch.stack(ls_res).float()
            lsw_t = torch.stack(ls_sw).float()
            if world > 1:
                dist.all_reduce(lc_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(lr_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(lsw_t, op=dist.ReduceOp.AVG)
            ge_err = [None]
            if rank == 0:
                try:
                    assert folded_g1 is not None and folded_c is not None
                    keys_ok = (
                        list(folded_g1.keys()) == list(folded_c.keys())
                        and {k: tuple(v.shape) for k, v in folded_g1.items()}
                        == {k: tuple(v.shape) for k, v in folded_c.items()}
                    )
                    res_diff = float((lc_t[2:] - lr_t).abs().max().item())
                    sw_diff = float((lc_t[2:] - lsw_t).abs().max().item())
                    assert keys_ok, "Gate (e) folded checkpoint key/shape mismatch!"
                    assert res_diff <= 1e-4, f"Gate (e) resume loss diff too high: {res_diff}"
                    assert sw_diff <= 2e-2, f"Gate (e) gd_g1->gd_a1 switch loss diff too high: {sw_diff}"
                    _emit_timing(
                        "[a1:gate_e] "
                        + json.dumps(
                            {
                                "ok": True,
                                "keys_match": keys_ok,
                                "num_keys": len(folded_c),
                                "resume_max_dloss": round(res_diff, 8),
                                "g1_to_a1_switch_max_dloss": round(sw_diff, 8),
                                "cont_losses": [round(float(x), 6) for x in lc_t.cpu().tolist()],
                                "resumed_losses_3_4": [round(float(x), 6) for x in lr_t.cpu().tolist()],
                                "g1_to_a1_losses_3_4": [round(float(x), 6) for x in lsw_t.cpu().tolist()],
                            },
                            separators=(",", ":"),
                        )
                    )
                except Exception:
                    traceback.print_exc()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    ge_err[0] = traceback.format_exc()
            if world > 1:
                dist.broadcast_object_list(ge_err, src=0)
            if ge_err[0] is not None:
                if use_ddp and dist.is_initialized():
                    dist.destroy_process_group()
                raise RuntimeError(f"rank 0 Gate (e) check failed:\n{ge_err[0]}")
            del (
                init_sd_e, init_mtp_e, folded_g1, folded_c, ge_batches,
                saved_rank_sd, saved_shared_bcast, saved_model_sd, saved_mtp_sd, saved_mtp_opt_sd,
            )

            # Free outer 130M model/opt/workspaces so 520M has full 80 GiB HBM headroom
            del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, mtp_flat_buf, mtp_flat_views, mtp_params, mtp_zero_amask
            if gW_acc is not None:
                del gW_acc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if device.type == "cuda":
                ab_shapes = [
                    ("130m", dict(SHAPE_PRESETS["130m"])),
                    ("300m", dict(SHAPE_PRESETS["300m"])),
                    ("520m", dict(SHAPE_PRESETS["520m"])),
                ]
            else:
                ab_shapes = [
                    ("130m_cpu", dict(layers=2, hidden=128, inter=256, heads=4, kv_heads=1, head_dim=64, qk_l2_clip=16.0, batch=max(world, 2), micro=1, act_ckpt=0)),
                    ("300m_cpu", dict(layers=2, hidden=192, inter=384, heads=3, kv_heads=1, head_dim=64, qk_l2_clip=16.0, batch=max(world, 2), micro=1, act_ckpt=0)),
                    ("520m_cpu", dict(layers=2, hidden=128, inter=256, heads=4, kv_heads=1, head_dim=64, qk_l2_clip=16.0, batch=max(world * 2, 4), micro=1, act_ckpt=0)),
                ]

            all3_reports: dict = {}
            n_ab_s = int(args.all3_ab_steps)
            for sh_name, spec in ab_shapes:
                B_s = max(world, int(spec["batch"]))
                if B_s % world != 0:
                    B_s = ((B_s + world - 1) // world) * world
                bl_s = B_s // world
                micro_s = min(bl_s, max(1, int(spec["micro"])))
                while bl_s % micro_s != 0 and micro_s > 1:
                    micro_s -= 1
                n_micro_s = bl_s // micro_s
                N_micro_s = micro_s * T

                if device.type == "cuda":
                    if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                        cs_s = sorted({int(spec["hidden"]), int(spec["kv_heads"]) * int(spec["head_dim"])})
                        obj_s = [{}, [], None]
                        if rank == 0:
                            try:
                                ch_s, ln_s = inkling_static_sconv.select_bwd_impl(device, cs_s, N=N_micro_s, iters=20)
                                obj_s = [ch_s, ln_s, None]
                            except Exception:
                                traceback.print_exc()
                                sys.stdout.flush()
                                sys.stderr.flush()
                                obj_s = [{}, [], traceback.format_exc()]
                        if world > 1:
                            dist.broadcast_object_list(obj_s, src=0)
                        if obj_s[2] is not None:
                            if use_ddp and dist.is_initialized():
                                dist.destroy_process_group()
                            raise RuntimeError(f"rank 0 select_bwd_impl ({sh_name}) failed:\n{obj_s[2]}")
                        inkling_static_sconv.BWD_IMPL.clear()
                        inkling_static_sconv.BWD_IMPL.update(obj_s[0])
                        if rank == 0:
                            for line in obj_s[1]:
                                print(f"[{sh_name}] {line}", flush=True)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                if args.compile and device.type == "cuda":
                    torch._dynamo.reset()
                    M.compile_blocks()
                    OZ.compile_optim_helpers()

                s_ns = argparse.Namespace(**vars(args))
                for k_sp, v_sp in spec.items():
                    setattr(s_ns, k_sp, v_sp)
                total_steps_s = max(1, stream.n // B_s)
                mcfg_s = build_model_config(s_ns, ctok)
                model_s = M.Inkling2Mini(mcfg_s).to(device)
                model_s.init_weights(args.seed)
                model_s.surface_rows = surf_rows_all
                LEX.zero_non_owner_(model_s.embed.weight.data, surf_rows_all)
                model_s.head_surface_rows = surf_rows_all
                LEX.zero_non_owner_(model_s.lm_head.weight.data, surf_rows_all)

                if device.type == "cuda":
                    CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg_s["hidden"], device)

                batch_mult_s = float(B_s) / 16.0
                sde_mult_s = (batch_mult_s ** 0.35) if batch_mult_s > 1.001 else 1.0
                base_scale_s = ((512.0 / float(mcfg_s["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult_s
                peak_lr_s = 0.02 * base_scale_s
                peak_adam_lr_s = 0.008 * base_scale_s
                peak_mtp_lr_s = 0.003 * base_scale_s
                warmup_steps_s = min(200, max(1, total_steps_s // 100))

                opt_s = OZ.ShardedInklingMuonH(
                    model_s, rank=rank, world=world, horizon_b2=True,
                    mom_warm_steps=min(200, max(2, total_steps_s // 20)),
                    emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                )
                if args.compile and device.type == "cuda":
                    opt_s.warmup_compiled_helpers()

                mtp_cap_micro_s = max(16, min(int(args.mtp_cap) // n_micro_s, N_micro_s))
                mtp_mod_s = ToolCallMTPAdapter(mcfg_s["hidden"], eps=mcfg_s["eps"]).to(device)
                mtp_mod_s.init_weights(args.seed)
                mtp_params_s = list(mtp_mod_s.parameters())
                mtp_flat_numel_s = sum(p.numel() for p in mtp_params_s)
                mtp_flat_buf_s = torch.zeros(mtp_flat_numel_s, dtype=torch.float32, device=device)
                mtp_flat_views_s = []
                off_ms = 0
                for p in mtp_params_s:
                    nm = p.numel()
                    fv = mtp_flat_buf_s[off_ms : off_ms + nm].view_as(p)
                    mtp_flat_views_s.append(fv)
                    p.grad = fv
                    off_ms += nm

                def _make_mtp_opt_s():
                    return torch.optim.AdamW(
                        mtp_params_s, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                        fused=(device.type == "cuda"),
                    )

                mtp_opt_s = _make_mtp_opt_s()
                mtp_ws_s = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap_micro_s, vocab=ctok.vocab_size, hidden=mcfg_s["hidden"],
                    device=device, world=1, alloc_wgrad=False,
                )
                mtp_zero_amask_s = torch.zeros(mtp_cap_micro_s, dtype=torch.float32, device=device)
                ce_chunk_eff_s = min(int(args.ce_chunk), N_micro_s)
                ce_ws_s = CK.DenseBF16CEWorkspace(
                    chunk=ce_chunk_eff_s, vocab=ctok.vocab_size, hidden=mcfg_s["hidden"],
                    device=device, world=world, surf_rows=model_s.head_surface_rows,
                )
                gW_acc_s = torch.zeros_like(ce_ws_s.gW_fp32_pad) if n_micro_s > 1 else None
                head_works_s: list = []

                ab_sd_cpu = {k: v.detach().cpu().clone() for k, v in model_s.state_dict().items()}
                ab_mtp_sd_cpu = {k: v.detach().cpu().clone() for k, v in mtp_mod_s.state_dict().items()}

                def _run_step_s(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
                    t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                        step_1idx=step_1idx, total_steps=total_steps_s, peak_lr=peak_lr_s,
                        warmup_steps=warmup_steps_s, anneal_min=anneal_min,
                    )
                    if zero_lr:
                        lr_cur = 0.0
                    adam_lr_cur = peak_adam_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                    af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                        t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min,
                    )
                    w_lut_cur = (
                        af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                        + w6_cur * w_synth_lut + w7_cur * w_copy_lut
                    )
                    mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
                    micro_inputs = []
                    w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    for m_i in range(n_micro_s):
                        ids_2d = ids_bl[m_i * micro_s : (m_i + 1) * micro_s]
                        cats_2d = cats_bl[m_i * micro_s : (m_i + 1) * micro_s]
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
                                k2 = min(mtp_cap_micro_s, N_loc - 1)
                                jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                                _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                                w2_sel = w2_cand.index_select(0, idx2)
                                w2_tot_sum = w2_tot_sum + w2_sel.sum()
                            if lam3_cur > 0.0 and N_loc >= 3:
                                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                                k3 = min(mtp_cap_micro_s, N_loc - 2)
                                jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                                _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                                w3_sel = w3_cand.index_select(0, idx3)
                                w3_tot_sum = w3_tot_sum + w3_sel.sum()
                        micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

                    w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
                    w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
                    opt_s.zero_grads()
                    mtp_flat_buf_s.zero_()
                    for fv, p in zip(mtp_flat_views_s, mtp_params_s):
                        if p.grad is not fv:
                            p.grad = fv
                    head_works_s.clear()
                    if gW_acc_s is not None:
                        gW_acc_s.zero_()
                    loss_step = torch.zeros((), dtype=torch.float32, device=device)
                    W_det = opt_s.head_act.detach() if mtp_active else None
                    emb_det = None
                    if mtp_active:
                        emb_det = model_s.embed.weight.detach()
                        if model_s.surface_rows is not None and model_s.surface_rows.numel() > 0:
                            emb_det = LEX.compose_vocab(emb_det, model_s.surface_rows)
                    for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                        is_last = (m_i == n_micro_s - 1)
                        h = model_s.hidden(ids_1d, cu, mx)
                        if head_drop_cur > 0.0 and model_s.training:
                            h = F.dropout(h, p=head_drop_cur, training=True)
                        if n_micro_s == 1:
                            loss_m = CK.FusedDenseBF16CE.apply(
                                h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats[0], w_work, 1.0, ce_ws_s, opt_s.g_head_sh, head_works_s, args_stats_out,
                                conj_m, beta_conj_cur, True, 0.0,
                            )
                        else:
                            loss_m = CK.FusedDenseBF16CE.apply(
                                h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws_s, None, None, args_stats_out,
                                conj_m, beta_conj_cur, True, 0.0,
                            )
                            gW_acc_s.add_(ce_ws_s.gW_fp32_pad)
                            if is_last:
                                if world > 1 and dist.get_backend() != "gloo":
                                    head_works_s.append(
                                        dist.reduce_scatter_tensor(opt_s.g_head_sh, gW_acc_s, op=dist.ReduceOp.AVG, async_op=True)
                                    )
                                elif world > 1:
                                    head_works_s.append(dist.all_reduce(gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                                else:
                                    opt_s.g_head_sh.copy_(gW_acc_s[: opt_s.g_head_sh.shape[0]])
                        loss_step = loss_step + loss_m.detach()
                        tot_m = loss_m
                        if mtp_active:
                            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                                m2 = idx2.numel()
                                h2_in = h.index_select(0, idx2)
                                e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                                z2 = mtp_mod_s.head2(h2_in, e1_2)
                                tgt2 = tgt_1d.index_select(0, idx2 + 1)
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2, w2_sel, mtp_zero_amask_s[:m2],
                                    w_stats[1], None, 8.0, mtp_ws_s, None, None, None,
                                    None, 0.0, False, 0.0,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                                m3 = idx3.numel()
                                h3_in = h.index_select(0, idx3)
                                e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                                e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                                z3 = mtp_mod_s.head3(h3_in, e1_3, e2_3)
                                tgt3 = tgt_1d.index_select(0, idx3 + 2)
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3, w3_sel, mtp_zero_amask_s[:m3],
                                    w_stats[2], None, 8.0, mtp_ws_s, None, None, None,
                                    None, 0.0, False, 0.0,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                        tot_m.backward()

                    mtp_work = None
                    if mtp_active and world > 1:
                        for fv, p in zip(mtp_flat_views_s, mtp_params_s):
                            if p.grad is not fv:
                                if p.grad is not None:
                                    fv.copy_(p.grad)
                                p.grad = fv
                        mtp_work = dist.all_reduce(mtp_flat_buf_s, op=dist.ReduceOp.AVG, async_op=True)
                    gW_src_for_gloo = gW_acc_s if (n_micro_s > 1) else ce_ws_s.gW_fp32_pad
                    opt_s.step(
                        lr_cur, adam_lr_cur, gW_src_for_gloo, head_works_s,
                        mom_cd_frac=mom_cd_cur, batch_mult=batch_mult_s, fball_radius_scale=1.0,
                    )
                    if mtp_active:
                        if mtp_work is not None:
                            mtp_work.wait()
                        if lr_cur > 0.0:
                            mtp_norm = mtp_flat_buf_s.norm()
                            mtp_flat_buf_s.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                            mtp_lr = peak_mtp_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                            for grp in mtp_opt_s.param_groups:
                                grp["lr"] = mtp_lr
                            mtp_opt_s.step()
                    return loss_step

                def _ab_reset_s(a1_on: bool):
                    new_mtp_o = _make_mtp_opt_s()
                    IAF.configure_named_kernel_set("gd_a1" if a1_on else "gd_g1")
                    IAF._BOUNDS_CACHE.clear()
                    if hasattr(DKV64, "_BOUNDS128_CACHE"):
                        DKV64._BOUNDS128_CACHE.clear()
                    model_s.load_state_dict({k: v.to(device) for k, v in ab_sd_cpu.items()})
                    mtp_mod_s.load_state_dict({k: v.to(device) for k, v in ab_mtp_sd_cpu.items()})
                    mtp_flat_buf_s.zero_()
                    for fv, p in zip(mtp_flat_views_s, mtp_params_s):
                        p.grad = fv
                    opt_s.reset_from_model()
                    opt_s.zero_grads()
                    if gW_acc_s is not None:
                        gW_acc_s.zero_()
                    torch.manual_seed(133700 + args.seed * 100 + rank)
                    np.random.seed(133700 + args.seed * 100 + rank)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
                    return new_mtp_o

                if args.compile and device.type == "cuda":
                    warm_l = InklingLoader(stream, B_s, rank, world, 42 + args.seed, start_step=0, pin=True)
                    w_ids, w_cats = warm_l.next(device)
                    warm_l.stop()
                    for warm_on in (True, False):
                        mtp_opt_s = _ab_reset_s(warm_on)
                        _run_step_s(w_ids, w_cats, step_1idx=1, zero_lr=True)
                        torch.cuda.synchronize()
                    del w_ids, w_cats

                IAF._GL_STATE.clear()
                IAF._GL_REPORT.clear()
                ab_arms: dict[str, tuple[list[float], list[float], list[str], float]] = {}
                for arm_name, a1_on in (("a1_0", True), ("g1_0", False), ("g1_1", False), ("a1_1", True)):
                    mtp_opt_s = _ab_reset_s(a1_on)
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    if world > 1:
                        dist.barrier()
                    ab_loader = InklingLoader(stream, B_s, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
                    model_s.train()
                    ls_raw: list[torch.Tensor] = []
                    ts_raw: list[float] = []
                    t_arm0 = time.perf_counter()
                    for s_ab in range(n_ab_s):
                        ids_bl, cats_bl = ab_loader.next(device)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        t_step0 = time.perf_counter()
                        loss_t = _run_step_s(ids_bl, cats_bl, step_1idx=s_ab + 1, zero_lr=False)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        ts_raw.append((time.perf_counter() - t_step0) * 1000.0)
                        ls_raw.append(loss_t.detach())
                        if rank == 0 and ((s_ab + 1) % 50 == 0 or s_ab == 0 or (s_ab + 1) == n_ab_s):
                            print(
                                json.dumps({
                                    "shape": sh_name,
                                    "arm": arm_name,
                                    "step": s_ab + 1,
                                    "n_ab": n_ab_s,
                                    "wall_s": round(time.perf_counter() - t_arm0, 2),
                                }),
                                flush=True,
                            )
                    ab_loader.stop()
                    ms_t = torch.tensor(ts_raw, dtype=torch.float64, device=device)
                    ls_t = torch.stack(ls_raw).float()
                    mem_val = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    mem_t = torch.tensor([mem_val], dtype=torch.float64, device=device)
                    if world > 1:
                        dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                        dist.all_reduce(ls_t, op=dist.ReduceOp.AVG)
                        dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                    picks = sorted(f"{k[0]}_{int(k[1])}:{f.__name__}" for k, f in IAF._GL_STATE.items())
                    ab_arms[arm_name] = (
                        ms_t.cpu().tolist(),
                        ls_t.cpu().tolist(),
                        picks,
                        float(mem_t.item()),
                    )

                rep_err = [None]
                if rank == 0:
                    try:
                        c0_ms, c0_ls, c0_pk, c0_mem = ab_arms["a1_0"]
                        g0_ms, g0_ls, g0_pk, g0_mem = ab_arms["g1_0"]
                        g1_ms, g1_ls, _, g1_mem = ab_arms["g1_1"]
                        c1_ms, c1_ls, _, c1_mem = ab_arms["a1_1"]
                        w_drop = 20 if n_ab_s > 20 else 0
                        c0_med = statistics.median(c0_ms[w_drop:])
                        c1_med = statistics.median(c1_ms[w_drop:])
                        g0_med = statistics.median(g0_ms[w_drop:])
                        g1_med = statistics.median(g1_ms[w_drop:])
                        c_med = 0.5 * (c0_med + c1_med)
                        g_med = 0.5 * (g0_med + g1_med)
                        d_c0_g0 = [abs(c0_ls[i] - g0_ls[i]) for i in range(n_ab_s)]
                        d_g_self = [abs(g0_ls[i] - g1_ls[i]) for i in range(n_ab_s)]
                        d_c_self = [abs(c0_ls[i] - c1_ls[i]) for i in range(n_ab_s)]
                        sh_sum = {
                            "shape": sh_name,
                            "steps_per_arm": n_ab_s,
                            "warmup_dropped": w_drop,
                            "g1_arm0_med_ms": round(g0_med, 3),
                            "g1_arm1_med_ms": round(g1_med, 3),
                            "g1_median_ms": round(g_med, 3),
                            "a1_arm0_med_ms": round(c0_med, 3),
                            "a1_arm1_med_ms": round(c1_med, 3),
                            "a1_median_ms": round(c_med, 3),
                            "delta_ms": round(g_med - c_med, 3),
                            "speedup_x": round(g_med / max(1e-6, c_med), 4),
                            "dloss_step1": round(d_c0_g0[0], 8),
                            "max_dloss_200": round(max(d_c0_g0), 6),
                            "final_dloss_200": round(d_c0_g0[-1], 6),
                            "g1_self_max_dloss_200": round(max(d_g_self), 6),
                            "g1_self_final_dloss_200": round(d_g_self[-1], 6),
                            "a1_self_max_dloss_200": round(max(d_c_self), 6),
                            "a1_self_final_dloss_200": round(d_c_self[-1], 6),
                            "a1_picked": c0_pk,
                            "g1_picked": g0_pk,
                            "a1_mem_gb": round(max(c0_mem, c1_mem), 2),
                            "g1_mem_gb": round(max(g0_mem, g1_mem), 2),
                        }
                        _emit_timing(f"[a1:abba:{sh_name}] " + json.dumps(sh_sum, separators=(",", ":")))
                        all3_reports[sh_name] = {
                            "summary": sh_sum,
                            "arms": {
                                k_a: {
                                    "step_ms": [round(x, 3) for x in v_a[0]],
                                    "losses": [round(x, 6) for x in v_a[1]],
                                }
                                for k_a, v_a in ab_arms.items()
                            },
                        }
                        os.makedirs(args.out, exist_ok=True)
                        with open(os.path.join(args.out, "a1_all3_timing.json"), "w", encoding="utf-8") as f:
                            json.dump(all3_reports, f, indent=2)
                    except Exception:
                        traceback.print_exc()
                        sys.stdout.flush()
                        sys.stderr.flush()
                        rep_err[0] = traceback.format_exc()
                if world > 1:
                    dist.broadcast_object_list(rep_err, src=0)
                if rep_err[0] is not None:
                    if use_ddp and dist.is_initialized():
                        dist.destroy_process_group()
                    raise RuntimeError(f"rank 0 ABBA summary ({sh_name}) failed:\n{rep_err[0]}")

                del model_s, opt_s, mtp_mod_s, mtp_opt_s, mtp_ws_s, ce_ws_s
                del mtp_flat_buf_s, mtp_flat_views_s, mtp_params_s, mtp_zero_amask_s, ab_sd_cpu, ab_mtp_sd_cpu
                if gW_acc_s is not None:
                    del gW_acc_s
                IAF._BOUNDS_CACHE.clear()
                IAF._BOUNDS_OWNER = (None, None, -1, -1)
                if hasattr(DKV64, "_BOUNDS128_CACHE"):
                    DKV64._BOUNDS128_CACHE.clear()
                if hasattr(DKV64, "_BOUNDS128_OWNER"):
                    DKV64._BOUNDS128_OWNER = (None, None, -1, -1)
                IAF._GL_STATE.clear()
                IAF._GL_REPORT.clear()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Rebuild clean outer 130M model/opt/workspaces for clocked run + official Dev scoring export
            IAF.configure_named_kernel_set("gd_a1")
            if device.type == "cuda" and kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
            if args.compile and device.type == "cuda":
                torch._dynamo.reset()
                M.compile_blocks()
                OZ.compile_optim_helpers()
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(args.seed)
            model.surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            model.head_surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            opt = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world, horizon_b2=True,
                mom_warm_steps=min(200, max(2, total_steps // 20)),
                emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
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
            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
            if args.compile and device.type == "cuda":
                init_sd2 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                init_mtp_sd2 = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
                warm_loader2 = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                b_ids2, b_cats2 = warm_loader2.next(device)
                warm_loader2.stop()
                run_step(b_ids2, b_cats2, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                model.load_state_dict({k: v.to(device) for k, v in init_sd2.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd2.items()})
                del init_sd2, init_mtp_sd2, b_ids2, b_cats2
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                opt.reset_from_model()
                opt.zero_grads()

        elif (args.compile or run_ab_g1) and device.type == "cuda":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

            def _restore_exact_seed0() -> None:
                nonlocal mtp_opt
                model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv
                opt.reset_from_model()
                opt.zero_grads()
                if gW_acc is not None:
                    gW_acc.zero_()
                IAF._BOUNDS_CACHE.clear()
                torch.manual_seed(133700 + args.seed * 100 + rank)
                np.random.seed(133700 + args.seed * 100 + rank)
                torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()

            if run_ab_g1:
                n_ab = int(args.step_cap) if int(args.step_cap) > 0 else 200
                IAF.configure_named_kernel_set("gd_g1")
                IAF._GL_REPORT.clear()
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                g1_ref_picked = sorted({fn.__name__ for fn in IAF._GL_STATE.values()})
                _restore_exact_seed0()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                if world > 1:
                    dist.barrier()

                ref_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                model.train()
                ref_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
                ref_losses: list[torch.Tensor] = []
                t_ref0 = time.perf_counter()
                for s_i in range(n_ab):
                    r_ids, r_cats = ref_loader.next(device)
                    e0 = torch.cuda.Event(enable_timing=True)
                    e1 = torch.cuda.Event(enable_timing=True)
                    e0.record()
                    r_loss, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_i + 1, zero_lr=False)
                    e1.record()
                    ref_evs.append((e0, e1))
                    ref_losses.append(r_loss.detach())
                    if rank == 0 and ((s_i + 1) % 50 == 0 or s_i == 0 or (s_i + 1) == n_ab):
                        print(
                            json.dumps({
                                "g1_ref_step": s_i + 1,
                                "n_ab": n_ab,
                                "wall_s": round(time.perf_counter() - t_ref0, 2),
                            }),
                            flush=True,
                        )
                ref_loader.stop()
                torch.cuda.synchronize()

                ms_t = torch.tensor([a.elapsed_time(b) for a, b in ref_evs], dtype=torch.float32, device=device)
                ls_t = torch.stack(ref_losses).float()
                mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30)], dtype=torch.float32, device=device)
                if world > 1:
                    dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                    dist.all_reduce(ls_t, op=dist.ReduceOp.AVG)
                    dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
                g1_ref_ms_list = ms_t.cpu().tolist()
                g1_ref_ls_list = ls_t.cpu().tolist()
                g1_ref_mem_gb = float(mem_t.item())
                del ref_evs, ref_losses, ms_t, ls_t, mem_t

                _restore_exact_seed0()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                IAF.configure_named_kernel_set("gd_a1")
                IAF._GL_REPORT.clear()
                if world > 1:
                    dist.barrier()

            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            torch.cuda.synchronize()
            _restore_exact_seed0()
            del init_sd, init_mtp_sd
        compile_s = round(time.perf_counter() - t_comp0, 2)

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        torch.manual_seed(133700 + args.seed * 100 + rank)
        np.random.seed(133700 + args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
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
        plan_err = [None]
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
                    "sconv_bwd_choice": {str(k): v for k, v in sconv_bwd_choice.items()},
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)
                logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
            except Exception:
                traceback.print_exc()
                sys.stdout.flush()
                sys.stderr.flush()
                plan_err[0] = traceback.format_exc()
        if world > 1:
            dist.broadcast_object_list(plan_err, src=0)
        if plan_err[0] is not None:
            if use_ddp and dist.is_initialized():
                dist.destroy_process_group()
            raise RuntimeError(f"rank 0 plan setup failed:\n{plan_err[0]}")

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_steps = total_steps
        if is_smoke_lane:
            stop_steps = min(total_steps, 10)
        elif int(args.step_cap) > 0:
            stop_steps = min(total_steps, int(args.step_cap))
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        ev_cap = max(250, int(args.step_cap)) if device.type == "cuda" else 0
        step_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        step_losses_all: list[torch.Tensor] = []

        while step < stop_steps:
            ids_bl, cats_bl = loader.next(device)
            clock.start()
            rec_ev = (step < ev_cap)
            if rec_ev:
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            if rec_ev:
                ev1.record()
                step_evs.append((ev0, ev1))
                step_losses_all.append(loss.detach())
            go = clock.stop()
            step += 1
            losses.append(loss)
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == stop_steps or not go:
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
            if step >= stop_steps:
                stop_reason = "step_cap" if stop_steps < total_steps else "completed_frac"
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

        if device.type == "cuda" and step_evs:
            torch.cuda.synchronize()
            cand_ms_t = torch.tensor([a.elapsed_time(b) for a, b in step_evs], dtype=torch.float32, device=device)
            cand_ls_t = torch.stack(step_losses_all).float()
            cand_mem_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30)], dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(cand_ms_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(cand_ls_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(cand_mem_t, op=dist.ReduceOp.MAX)
            cand_ms = cand_ms_t.cpu().tolist()
            cand_ls = cand_ls_t.cpu().tolist()
            cand_mem_gb = float(cand_mem_t.item())
            cand_picked = sorted(f"{k[0]}_{int(k[1])}:{f.__name__}" for k, f in IAF._GL_STATE.items())
            timing_err = [None]
            if rank == 0:
                try:
                    steady = cand_ms[20:] if len(cand_ms) > 20 else cand_ms
                    st_sorted = sorted(steady)
                    n_st = len(st_sorted)
                    timing_rec: dict = {
                        "shape": str(args.shape),
                        "layers": int(args.layers),
                        "hidden": int(args.hidden),
                        "inter": int(args.inter),
                        "heads": int(args.heads),
                        "kv_heads": int(args.kv_heads),
                        "head_dim": int(args.head_dim),
                        "batch": B,
                        "micro": micro,
                        "steps_recorded": len(cand_ms),
                        "warmup_dropped": 20 if len(cand_ms) > 20 else 0,
                        "a1_median_ms": round(statistics.median(steady), 3),
                        "a1_mean_ms": round(statistics.mean(steady), 3),
                        "a1_p10_ms": round(st_sorted[max(0, int(0.10 * (n_st - 1)))], 3),
                        "a1_p90_ms": round(st_sorted[min(n_st - 1, int(0.90 * (n_st - 1)))], 3),
                        "a1_mem_gb": round(cand_mem_gb, 2),
                        "a1_picked": cand_picked,
                        "loss_step1": round(cand_ls[0], 6),
                        "loss_final": round(cand_ls[-1], 6),
                    }
                    if g1_ref_ms_list is not None and g1_ref_ls_list is not None:
                        n_cmp = min(len(cand_ls), len(g1_ref_ls_list))
                        dls = [abs(cand_ls[i] - g1_ref_ls_list[i]) for i in range(n_cmp)]
                        g1_st = g1_ref_ms_list[20:] if len(g1_ref_ms_list) > 20 else g1_ref_ms_list
                        g1_med = statistics.median(g1_st)
                        c_med = statistics.median(steady)
                        timing_rec.update({
                            "g1_median_ms": round(g1_med, 3),
                            "g1_mean_ms": round(statistics.mean(g1_st), 3),
                            "g1_mem_gb": round(g1_ref_mem_gb, 2),
                            "g1_picked": g1_ref_picked,
                            "delta_ms": round(g1_med - c_med, 3),
                            "speedup_x": round(g1_med / max(1e-6, c_med), 4),
                            "g1_loss_step1": round(g1_ref_ls_list[0], 6),
                            "g1_loss_final": round(g1_ref_ls_list[n_cmp - 1], 6),
                            "dloss_step1": round(dls[0], 8),
                            "dloss_step2": round(dls[1], 8) if n_cmp > 1 else 0.0,
                            "max_dloss_200": round(max(dls), 6),
                            "final_dloss_200": round(dls[n_cmp - 1], 6),
                        })
                    _emit_timing("[a1:timing] " + json.dumps(timing_rec, separators=(",", ":")))
                    with open(os.path.join(args.out, "a1_timing.json"), "w", encoding="utf-8") as f:
                        json.dump(
                            {
                                "summary": timing_rec,
                                "a1_step_ms": [round(x, 3) for x in cand_ms],
                                "a1_losses": [round(x, 6) for x in cand_ls],
                                "g1_step_ms": [round(x, 3) for x in (g1_ref_ms_list or [])],
                                "g1_losses": [round(x, 6) for x in (g1_ref_ls_list or [])],
                            },
                            f,
                            indent=2,
                        )
                except Exception:
                    traceback.print_exc()
                    sys.stdout.flush()
                    sys.stderr.flush()
                    timing_err[0] = traceback.format_exc()
            if world > 1:
                dist.broadcast_object_list(timing_err, src=0)
            if timing_err[0] is not None:
                if use_ddp and dist.is_initialized():
                    dist.destroy_process_group()
                raise RuntimeError(f"rank 0 timing report failed:\n{timing_err[0]}")
            del step_evs, step_losses_all, cand_ms_t, cand_ls_t, cand_mem_t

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
        if rank == 0:
            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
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


if __name__ == "__main__":
    main()
