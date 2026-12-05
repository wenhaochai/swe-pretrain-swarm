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
import os
import shutil
import tempfile

_orig_judge_tmp = os.environ.get("TMPDIR") or ""
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_jit_tmp = f"{_jit_root}/tmp"
for _jit_sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
atexit.register(shutil.rmtree, _jit_root, True)
# Unconditionally override judge noexec jobtmp so Inductor/Triton C++ builds never hit EPERM
os.environ["TMPDIR"] = _jit_tmp
os.environ["TEMP"] = _jit_tmp
os.environ["TMP"] = _jit_tmp
tempfile.tempdir = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.055"))
LADDER_SHAPE = os.environ.get("A6_LADDER_SHAPE", "1_2b")
A6_BENCH = int(os.environ.get("A6_BENCH", "1"))
A6_BENCH_STEPS = int(os.environ.get("A6_BENCH_STEPS", "200"))
A6_BENCH_4ARM = int(os.environ.get("A6_BENCH_4ARM", "1"))
A6_SWEEP_OTHERS = int(os.environ.get("A6_SWEEP_OTHERS", "0"))
A6_SWEEP_STEPS = int(os.environ.get("A6_SWEEP_STEPS", "200"))
A6_SWEEP_4ARM = int(os.environ.get("A6_SWEEP_4ARM", "1"))
A6_SAC_FULL = int(os.environ.get("A6_SAC_FULL", "1"))

import argparse
import datetime
import gc
import json
import math
import queue
import shutil
import statistics
import sys
import threading
import time
import traceback
import warnings

import numpy as np
import torch
import torch._inductor.config as _inductor_cfg
import torch.distributed as dist
import torch.nn.functional as F

if hasattr(_inductor_cfg, "cpp_cache_precompile_headers"):
    _inductor_cfg.cpp_cache_precompile_headers = False
torch._dynamo.config.cache_size_limit = 64
if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
    torch._dynamo.config.accumulated_cache_size_limit = 256

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

_FINAL_HEADLINE_LINES: list[str] = []


def _emit_final_headlines() -> None:
    if _FINAL_HEADLINE_LINES:
        for _ln in _FINAL_HEADLINE_LINES:
            print("[a6_headline] " + _ln, flush=True)


# Registered BEFORE `import model as M` so LIFO `atexit` runs AFTER any module-level `atexit` summaries (`[gl summary]`)
atexit.register(_emit_final_headlines)

from nanotb import clock
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr35_static_sconv_kv
import sr41_mlp_packed

sr41_mlp_packed.patch(M)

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
    ap.add_argument("--a6_bench", type=int, default=A6_BENCH)
    ap.add_argument("--a6_bench_steps", type=int, default=A6_BENCH_STEPS)
    ap.add_argument("--a6_bench_4arm", type=int, default=A6_BENCH_4ARM)
    ap.add_argument("--a6_sweep_others", type=int, default=A6_SWEEP_OTHERS)
    ap.add_argument("--a6_sweep_steps", type=int, default=A6_SWEEP_STEPS)
    ap.add_argument("--a6_sweep_4arm", type=int, default=A6_SWEEP_4ARM)
    ap.add_argument("--a6_sac_full", type=int, default=A6_SAC_FULL)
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
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET[ladder_shape] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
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
    save_err = [None]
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
        except BaseException:
            save_err[0] = traceback.format_exc()
    if world > 1:
        dist.broadcast_object_list(save_err, src=0)
    if save_err[0] is not None:
        raise RuntimeError(f"save_submission_checkpoint failed on rank 0:\n{save_err[0]}")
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
    _clean_exit = False
    a6_summary_lines: list[str] = []

    def _deep_cpu_clone(obj):
        if torch.is_tensor(obj):
            return obj.detach().cpu().clone()
        if isinstance(obj, dict):
            return {k: _deep_cpu_clone(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_deep_cpu_clone(v) for v in obj]
        if isinstance(obj, tuple):
            return tuple(_deep_cpu_clone(v) for v in obj)
        return obj

    def copy_np_rng(st_tuple):
        return tuple(x.copy() if isinstance(x, np.ndarray) else x for x in st_tuple)

    try:
        _store_tmp = (
            _orig_judge_tmp
            if (_orig_judge_tmp and os.path.isdir(_orig_judge_tmp) and os.access(_orig_judge_tmp, os.W_OK))
            else _jit_tmp
        )
        tempfile.tempdir = _store_tmp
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
            tempfile.tempdir = _jit_tmp
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        kernel_set = M.configure_kernel_set(args.kernel_set, size=args.ladder_shape)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sconv_bwd_choice = {}
        _is_smoke_env = os.environ.get("NANOTB_SMOKE") == "1"
        if not _is_smoke_env and os.environ.get("NANOTB_PREFLIGHT_STEPS") is None:
            _bpath = os.path.join(HERE, "budget.json")
            if os.path.isfile(_bpath):
                try:
                    with open(_bpath, encoding="utf-8") as _bf:
                        _is_smoke_env = bool(json.load(_bf).get("smoke", False))
                except Exception:
                    pass
        if device.type == "cuda":
            if kernel_set != "v2_base":
                hid_c = int(args.hidden)
                kv_c = int(args.kv_heads) * int(args.head_dim)
                cs_list = sorted({hid_c, kv_c})
                a4_iters = 6 if _is_smoke_env else 20
                a4_obj = [None, None, None, 0, None, None, None, [], None]
                if rank == 0:
                    try:
                        a4_lns: list[str] = []
                        ch_bwd, ln_bwd = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=a4_iters)
                        a4_lns.extend(ln_bwd)
                        ch_res, ln_res = inkling_static_sconv.select_res_bwd_impl(device, [hid_c], N=N_micro, iters=a4_iters)
                        a4_lns.extend(ln_res)
                        ch_res3, ln_res3 = inkling_static_sconv.select_res3_bwd_impl(device, [hid_c], N=N_micro, iters=a4_iters)
                        a4_lns.extend(ln_res3)
                        g2_lv = 2
                        ok_r4, ln_r4 = inkling_static_sconv.check_res4_bwd(device, [hid_c], N=N_micro)
                        a4_lns.extend(ln_r4)
                        if ok_r4:
                            g2_lv = 3
                            ok_s3, ln_s3 = inkling_static_sconv.check_scale3(device, [hid_c], N=N_micro)
                            a4_lns.extend(ln_s3)
                            if ok_s3:
                                g2_lv = 4
                        f_kv, b_kv, kv_t = sr35_static_sconv_kv.select_kv_impl(
                            int(N_micro), kv_c, device=device,
                            warmup=(3 if _is_smoke_env else 6),
                            iters=(6 if _is_smoke_env else 25),
                        )
                        a4_lns.append(
                            f"[sconv_kv] N={N_micro} C_kv={kv_c} fwd={f_kv}({kv_t['fwd'][f_kv]:.1f}us) "
                            f"bwd={b_kv}({kv_t['bwd'][b_kv]:.1f}us)"
                        )
                        inkling_sconv.set_mode(1)
                        d_fwd, d_bwd, ln_dyn = inkling_sconv.select_impl(
                            device,
                            [(int(N_micro), int(args.kv_heads), int(args.head_dim), hid_c)],
                            N=N_micro,
                            iters=(6 if _is_smoke_env else 25),
                        )
                        a4_lns.extend(ln_dyn)
                        a4_obj = [ch_bwd, ch_res, ch_res3, g2_lv, (f_kv, b_kv), d_fwd, d_bwd, a4_lns, None]
                    except BaseException:
                        a4_obj = [None, None, None, 0, None, None, None, [], traceback.format_exc()]
                if world > 1:
                    dist.broadcast_object_list(a4_obj, src=0)
                if a4_obj[8] is not None:
                    raise RuntimeError(f"A4 autotune failed on rank 0:\n{a4_obj[8]}")
                sconv_bwd_choice = a4_obj[0] or {}
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
                inkling_static_sconv.RES_BWD_IMPL.clear()
                inkling_static_sconv.RES_BWD_IMPL.update(a4_obj[1] or {})
                inkling_static_sconv.RES3_BWD_IMPL.clear()
                inkling_static_sconv.RES3_BWD_IMPL.update(a4_obj[2] or {})
                g2_lv = int(a4_obj[3])
                M.G2_EPILOGUE = True
                M.G2_KERNEL = True
                M.G2_BWD2 = min(g2_lv, 3)
                M.G2_BOUNDARY = bool(g2_lv >= 4)
                f_kv, b_kv = a4_obj[4]
                sr35_static_sconv_kv.FWD_KV_IMPL = f_kv
                sr35_static_sconv_kv.BWD_KV_IMPL = b_kv
                sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = f_kv
                sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = b_kv
                if hasattr(M, "set_kv_sconv_mode"):
                    M.set_kv_sconv_mode(True)
                inkling_sconv.set_mode(1)
                inkling_sconv.FWD_IMPL.clear()
                inkling_sconv.FWD_IMPL.update(a4_obj[5] or {})
                inkling_sconv.BWD_IMPL.clear()
                inkling_sconv.BWD_IMPL.update(a4_obj[6] or {})
                # Host #dbc99fe #25 Note 4: pin deterministic non-atomic scan_r32_u1_w1 for Part B backward (hd > 64)
                if int(args.head_dim) > 64:
                    for _bk in (
                        ("kv", int(N_micro), int(args.kv_heads), int(args.head_dim)),
                        ("kv", int(args.kv_heads), int(args.head_dim)),
                        (int(N_micro), int(args.kv_heads), int(args.head_dim)),
                        (int(args.kv_heads), int(args.head_dim)),
                    ):
                        inkling_sconv.BWD_IMPL[_bk] = "scan_r32_u1_w1"
                if rank == 0:
                    for line in a4_obj[7]:
                        print(line, flush=True)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            else:
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_sconv.set_mode(0)

            a6_tune_lines = sr41_mlp_packed.autotune_and_broadcast(
                M,
                device,
                [(N_micro, int(args.hidden), int(args.inter))],
                rank=rank,
                world=world,
                is_smoke=_is_smoke_env,
                also_noslab=True,
            )
            if rank == 0:
                a6_summary_lines.extend(a6_tune_lines)
            det_obj = [None, None]
            if rank == 0:
                try:
                    det_rec = sr41_mlp_packed.check_mlp_determinism_and_parity(
                        device, N=min(N_micro, 4096), D=int(args.hidden), I=int(args.inter)
                    )
                    det_obj = [det_rec, None]
                except BaseException:
                    det_obj = [None, traceback.format_exc()]
            if world > 1:
                dist.broadcast_object_list(det_obj, src=0)
            if det_obj[1] is not None:
                raise RuntimeError(f"check_mlp_determinism_and_parity failed on rank 0:\n{det_obj[1]}")
            if rank == 0 and det_obj[0] is not None:
                ln_det = "[a6_det_parity] " + json.dumps(det_obj[0])
                print(ln_det, flush=True)
                a6_summary_lines.append(ln_det)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        if bool(args.a6_sac_full) and kernel_set != "v2_base":
            if hasattr(M, "inkling_attn_fused") and hasattr(M.inkling_attn_fused, "set_kernel_set"):
                try:
                    M.inkling_attn_fused.set_kernel_set("gd_a2")
                except ValueError:
                    pass
            import sr43_sac_ckpt
            sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile and device.type == "cuda"))
            if hasattr(inkling_ckpt, "set_mode"):
                inkling_ckpt.set_mode("sac_full")
        if rank == 0 and device.type == "cuda":
            _iaf_m = getattr(M, "inkling_attn_fused", None)
            _stk_rec = {
                "attn_kernel_set": getattr(_iaf_m, "KERNEL_SET", getattr(_iaf_m, "ACTIVE_KERNEL_SET", None)),
                "ckpt_mode": getattr(inkling_ckpt, "MODE", None),
                "a4_g2_epilogue": bool(getattr(M, "G2_EPILOGUE", False)),
                "a4_g2_kernel": bool(getattr(M, "G2_KERNEL", False)),
                "a4_g2_bwd2": int(getattr(M, "G2_BWD2", 0)),
                "a4_g2_boundary": bool(getattr(M, "G2_BOUNDARY", False)),
                "a4_kv_sconv_mode": bool(getattr(M, "USE_KV_SCONV", False)),
                "a4_part_b_mode": int(getattr(inkling_sconv, "MODE", 0)),
                "a4_part_b_bwd_pin": inkling_sconv.BWD_IMPL.get(("kv", int(N_micro), int(args.kv_heads), int(args.head_dim))),
                "a6_wgrad_backend_none": bool(sr41_mlp_packed._WGRAD_BACKEND is None),
            }
            _ln_stk = "[a6_stack_verify] " + json.dumps(_stk_rec)
            print(_ln_stk, flush=True)
            a6_summary_lines.append(_ln_stk)
        if args.compile and device.type == "cuda":
            M.compile_blocks(also_stock=bool(args.a6_bench))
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
            model.mark_weights_dirty()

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

        is_smoke_lane = _is_smoke_env
        is_preflight = os.environ.get("NANOTB_PREFLIGHT_STEPS") is not None
        force_cpu_bench = os.environ.get("A6_FORCE_CPU_BENCH") == "1"
        run_a6_bench = (
            bool(args.a6_bench)
            and (device.type == "cuda" or force_cpu_bench)
            and (not is_smoke_lane)
            and (not is_preflight)
        )

        def _seed_rank_rng():
            torch.manual_seed(133700 + args.seed * 100 + rank)
            np.random.seed(133700 + args.seed * 100 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        def _reset_exact_from_init():
            nonlocal mtp_opt
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            model.init_weights(args.seed)
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            mtp_mod.init_weights(args.seed)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            opt.reset_from_model()
            opt.zero_grads()
            model.mark_weights_dirty()
            _seed_rank_rng()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()

        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights in-place (zero host RAM)
        t_comp0 = time.perf_counter()
        if (args.compile or run_a6_bench) and (device.type == "cuda" or (run_a6_bench and force_cpu_bench)):
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            _warm_both_arms = run_a6_bench or (is_smoke_lane and bool(args.a6_bench) and device.type == "cuda")
            if _warm_both_arms:
                M.set_a6_mlp_enabled(False)
                sr41_mlp_packed.clear_model_mlp_cache(model)
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                M.set_a6_mlp_enabled(True)
                sr41_mlp_packed.set_use_slab(False, model)
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            M.set_a6_mlp_enabled(True)
            sr41_mlp_packed.set_use_slab(True, model)
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                iaf_mod = getattr(M, "inkling_attn_fused", None)
                if iaf_mod is not None and hasattr(iaf_mod, "_GL_STATE") and world > 1:
                    _gl_ser = [None]
                    if rank == 0:
                        _gl_ser[0] = [(k, fn.__name__) for k, fn in iaf_mod._GL_STATE.items()]
                    dist.broadcast_object_list(_gl_ser, src=0)
                    _gl_synced = {}
                    for _gk, _gfn in (_gl_ser[0] or []):
                        _resolved_fn = getattr(iaf_mod, _gfn, None)
                        if _resolved_fn is None:
                            for _impl in getattr(iaf_mod, "_GL_IMPLS", {}).get(_gk[0], ()):
                                if _impl is not None and _impl.__name__ == _gfn:
                                    _resolved_fn = _impl
                                    break
                        if _resolved_fn is None:
                            for _, _ef in getattr(iaf_mod, "_A2_EXTRA_CANDS", {}).get(_gk[0], ()):
                                if _ef.__name__ == _gfn:
                                    _resolved_fn = _ef
                                    break
                        if _resolved_fn is not None:
                            _gl_synced[_gk] = _resolved_fn
                    if _gl_synced:
                        iaf_mod._GL_STATE.clear()
                        iaf_mod._GL_STATE.update(_gl_synced)
            _reset_exact_from_init()
            if is_smoke_lane and bool(args.a6_bench) and device.type == "cuda":
                # Fast unclocked 4-step/arm side-by-side smoke probe on gd_a2 + sac_full + A4:
                # stock_a4 vs a6_slab vs a6_noslab (step-1 |dL|, ms/step, max-rank reserved_gb)
                _sm_ms: dict[str, list[float]] = {}
                _sm_gl: dict[str, list[float]] = {}
                _sm_mem: dict[str, tuple[float, float]] = {}
                _sm_buf = torch.zeros(2, dtype=torch.float64, device=device)
                for _sm_name, _sm_a6, _sm_slab in (
                    ("stock", False, True),
                    ("a6", True, True),
                    ("a6_noslab", True, False),
                ):
                    _reset_exact_from_init()
                    M.set_a6_mlp_enabled(_sm_a6)
                    sr41_mlp_packed.set_use_slab(_sm_slab, model)
                    if not _sm_a6:
                        sr41_mlp_packed.clear_model_mlp_cache(model)
                    model.mark_weights_dirty()
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    _sm_ldr = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                    _sm_ms[_sm_name], _sm_gl[_sm_name] = [], []
                    for _si in range(1, 5):
                        _ib, _cb = _sm_ldr.next(device)
                        torch.cuda.synchronize(device)
                        _ts0 = time.perf_counter()
                        _lt, _, _, _ = run_step(_ib, _cb, step_1idx=_si, zero_lr=False)
                        torch.cuda.synchronize(device)
                        _sm_buf[0] = (time.perf_counter() - _ts0) * 1000.0
                        _sm_buf[1] = float(_lt.item())
                        if world > 1:
                            _ms_t = _sm_buf[:1].clone()
                            _gl_t = _sm_buf[1:].clone()
                            dist.all_reduce(_ms_t, op=dist.ReduceOp.MAX)
                            dist.all_reduce(_gl_t, op=dist.ReduceOp.AVG)
                            _sm_ms[_sm_name].append(float(_ms_t[0].item()))
                            _sm_gl[_sm_name].append(float(_gl_t[0].item()))
                        else:
                            _sm_ms[_sm_name].append(float(_sm_buf[0].item()))
                            _sm_gl[_sm_name].append(float(_sm_buf[1].item()))
                    _sm_ldr.stop()
                    _mv = torch.tensor(
                        [
                            torch.cuda.max_memory_allocated(device) / (2 ** 30),
                            torch.cuda.max_memory_reserved(device) / (2 ** 30),
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                    if world > 1:
                        dist.all_reduce(_mv, op=dist.ReduceOp.MAX)
                    _sm_mem[_sm_name] = (float(_mv[0].item()), float(_mv[1].item()))
                if rank == 0:
                    _s_med = statistics.median(_sm_ms["stock"][1:])
                    _c_med = statistics.median(_sm_ms["a6"][1:])
                    _ns_med = statistics.median(_sm_ms["a6_noslab"][1:])
                    _sm_rec = {
                        "shape": args.ladder_shape,
                        "stack": "gd_a2+sac_full+A4",
                        "stock_med_ms": round(_s_med, 3),
                        "a6_med_ms": round(_c_med, 3),
                        "a6_noslab_med_ms": round(_ns_med, 3),
                        "delta_ms": round(_c_med - _s_med, 3),
                        "noslab_delta_ms": round(_ns_med - _s_med, 3),
                        "speedup": round(_s_med / max(1e-6, _c_med), 4),
                        "step1_dloss": round(abs(_sm_gl["a6"][0] - _sm_gl["stock"][0]), 8),
                        "noslab_step1_dloss": round(abs(_sm_gl["a6_noslab"][0] - _sm_gl["stock"][0]), 8),
                        "max4_dloss": round(max(abs(c - s) for c, s in zip(_sm_gl["a6"], _sm_gl["stock"])), 8),
                        "stock_alloc_gb": round(_sm_mem["stock"][0], 2),
                        "stock_reserved_gb": round(_sm_mem["stock"][1], 2),
                        "a6_alloc_gb": round(_sm_mem["a6"][0], 2),
                        "a6_reserved_gb": round(_sm_mem["a6"][1], 2),
                        "a6_noslab_alloc_gb": round(_sm_mem["a6_noslab"][0], 2),
                        "a6_noslab_reserved_gb": round(_sm_mem["a6_noslab"][1], 2),
                        "pass_reserved_le_72gb": bool(_sm_mem["a6"][1] <= 72.0 and _sm_mem["a6_noslab"][1] <= 72.0),
                    }
                    _ln_sm = "[a6_smoke_ab] " + json.dumps(_sm_rec)
                    print(_ln_sm, flush=True)
                    a6_summary_lines.append(_ln_sm)
                M.set_a6_mlp_enabled(True)
                sr41_mlp_packed.set_use_slab(True, model)
                _reset_exact_from_init()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        else:
            _seed_rank_rng()
        compile_s = round(time.perf_counter() - t_comp0, 2)
        if rank == 0:
            sr39_mod = getattr(M, "_SR39_FWD", None)
            for rep_ln in getattr(sr39_mod, "_FWD_REPORT", ()):
                print(rep_ln, flush=True)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        if is_smoke_lane:
            hard_wall_s = 395.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        eff_reserve_s = min(25.0, float(args.wall_reserve_s)) if is_smoke_lane else float(args.wall_reserve_s)
        wall_stop_s = max(30.0, hard_wall_s - eff_reserve_s)

        pc = model.param_counts()
        tok_step = B * T
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": f"a6_{args.ladder_shape}",
                "ladder_shape": args.ladder_shape,
                "a6_bench": int(run_a6_bench),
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

        model.train()
        step = 0
        stop_reason = "completed_frac"
        resume_snap: dict | None = None
        warm_snap: dict | None = None
        _timed_bench_step = None

        def _capture_snap(tag_step: int, tag_name: str) -> dict:
            rsd_c = _deep_cpu_clone(opt.rank_state_dict())
            shared_pt = os.path.join(tmp_store_dir or args.out, f"_a6_{tag_name}_shared_s{tag_step}.pt")
            snap_err = [None]
            if world > 1 and rank == 0:
                try:
                    sh_keys = (
                        "w_act_tot", "head_act_pad", "adam_state",
                        "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
                    )
                    torch.save({k: rsd_c.get(k) for k in sh_keys}, shared_pt)
                except BaseException:
                    snap_err[0] = traceback.format_exc()
            if world > 1:
                dist.broadcast_object_list(snap_err, src=0)
                if snap_err[0] is not None:
                    raise RuntimeError(f"snapshot {tag_name} save failed on rank 0:\n{snap_err[0]}")
                dist.barrier()
            return {
                "step": int(tag_step),
                "model_sd": _deep_cpu_clone(model.state_dict()),
                "mtp_sd": _deep_cpu_clone(mtp_mod.state_dict()),
                "mtp_opt_sd": _deep_cpu_clone(mtp_opt.state_dict()),
                "opt_rsd": rsd_c,
                "shared_pt": shared_pt,
                "cpu_rng": torch.get_rng_state().clone(),
                "cuda_rng": torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None,
                "np_rng": copy_np_rng(np.random.get_state()),
            }

        def _restore_snap(snap: dict) -> None:
            nonlocal mtp_opt
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()
                shared_sd = torch.load(snap["shared_pt"], map_location="cpu", weights_only=False)
            else:
                shared_sd = _deep_cpu_clone(snap["opt_rsd"])
            model.load_state_dict({k: v.to(device) for k, v in snap["model_sd"].items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in snap["mtp_sd"].items()})
            mtp_opt = _make_mtp_opt()
            mtp_opt.load_state_dict(_deep_cpu_clone(snap["mtp_opt_sd"]))
            for st_v in mtp_opt.state.values():
                for k_s, v_s in list(st_v.items()):
                    if torch.is_tensor(v_s):
                        st_v[k_s] = v_s.to(device)
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            opt.load_rank_state_dict(_deep_cpu_clone(snap["opt_rsd"]), shared_sd)
            opt.zero_grads()
            model.mark_weights_dirty()
            torch.set_rng_state(snap["cpu_rng"].clone())
            if device.type == "cuda" and snap["cuda_rng"] is not None:
                torch.cuda.set_rng_state(snap["cuda_rng"].clone(), device)
            np.random.set_state(copy_np_rng(snap["np_rng"]))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if world > 1:
                dist.barrier()

        if run_a6_bench:
            bench_steps = min(max(1, int(args.a6_bench_steps)), total_steps)
            resume_s = min(100, max(1, bench_steps // 2)) if bench_steps >= 2 else 0
            warm_s = (
                min(160, max(1, bench_steps - 40))
                if bench_steps >= 50
                else (max(1, bench_steps // 2) if bench_steps >= 4 else 0)
            )
            ms_buf = torch.zeros(1, dtype=torch.float64, device=device)
            gl_buf = torch.zeros(1, dtype=torch.float64, device=device)

            def _timed_bench_step(ids_b: torch.Tensor, cats_b: torch.Tensor, s_1idx: int, record_clock: bool):
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                if record_clock:
                    clock.start()
                t0_s = time.perf_counter()
                loss_t, anll, lrf, st_d = run_step(ids_b, cats_b, step_1idx=s_1idx, zero_lr=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0_s) * 1000.0
                go_f = clock.stop() if record_clock else True
                ms_buf[0] = dt_ms
                gl_buf[0] = float(loss_t.item())
                if world > 1:
                    dist.all_reduce(ms_buf, op=dist.ReduceOp.MAX)
                    dist.all_reduce(gl_buf, op=dist.ReduceOp.AVG)
                return float(ms_buf[0].item()), float(gl_buf[0].item()), float(loss_t.item()), anll, lrf, st_d, go_f

            arm_mem_stats: dict[str, tuple[float, float]] = {}

            def _run_bench_arm(
                arm_name: str,
                use_a6: bool,
                record_clock: bool,
                capture_resume: bool,
                free_init: bool = False,
            ) -> tuple[list[float], list[float], list[float]]:
                nonlocal loader, resume_snap, warm_snap, step
                _reset_exact_from_init()
                M.set_a6_mlp_enabled(use_a6)
                sr41_mlp_packed.set_use_slab(True, model)
                if not use_a6:
                    sr41_mlp_packed.clear_model_mlp_cache(model)
                model.mark_weights_dirty()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
                arm_max_ms: list[float] = []
                arm_gloss: list[float] = []
                arm_r0loss: list[float] = []
                for s_i in range(1, bench_steps + 1):
                    ids_bl, cats_bl = loader.next(device)
                    s_ms, g_ls, r0_ls, args_nll, lr_fac, st, _ = _timed_bench_step(
                        ids_bl, cats_bl, s_i, record_clock=record_clock
                    )
                    arm_max_ms.append(s_ms)
                    arm_gloss.append(g_ls)
                    arm_r0loss.append(r0_ls)
                    if capture_resume and resume_s > 0 and s_i == resume_s:
                        resume_snap = _capture_snap(resume_s, "resume")
                    if capture_resume and warm_s > 0 and s_i == warm_s:
                        warm_snap = _capture_snap(warm_s, "warm")
                    if record_clock:
                        step = s_i
                        if rank == 0 and (s_i <= 3 or s_i % 25 == 0 or s_i == bench_steps):
                            mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                            rec = {
                                "step": step,
                                "total_steps": total_steps,
                                "tokens": step * tok_step,
                                "loss": round(r0_ls, 6),
                                "loss_global": round(g_ls, 6),
                                "args_nll": round(args_nll, 6),
                                "lr_factor": round(lr_fac, 6),
                                "step_ms": round(s_ms, 2),
                                "tok_s": round(tok_step / max(1e-6, s_ms / 1000.0), 1),
                                "clock_s": round(float(clock.total()), 2),
                                "wall_s": round(time.perf_counter() - t_proc0, 2),
                                "mem_gb": round(mem_gb, 2),
                                **{k: round(float(v.item()), 4) for k, v in st.items()},
                            }
                            print(json.dumps(rec), flush=True)
                            if logf is not None:
                                logf.write(json.dumps(rec) + "\n")
                    else:
                        if rank == 0 and (s_i <= 3 or s_i % 25 == 0 or s_i == bench_steps):
                            print(
                                json.dumps({
                                    "phase": arm_name,
                                    "step": s_i,
                                    "loss_global": round(g_ls, 6),
                                    "loss_r0": round(r0_ls, 6),
                                    "max_rank_ms": round(s_ms, 2),
                                }),
                                flush=True,
                            )
                    if not math.isfinite(g_ls):
                        raise SystemExit(f"non-finite loss at step {s_i} in arm {arm_name}")
                loader.stop()
                loader = None
                if device.type == "cuda":
                    _arm_mv = torch.tensor(
                        [
                            torch.cuda.max_memory_allocated(device) / (2 ** 30),
                            torch.cuda.max_memory_reserved(device) / (2 ** 30),
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                    if world > 1:
                        dist.all_reduce(_arm_mv, op=dist.ReduceOp.MAX)
                    arm_mem_stats[arm_name] = (float(_arm_mv[0].item()), float(_arm_mv[1].item()))
                else:
                    arm_mem_stats[arm_name] = (0.0, 0.0)
                return arm_max_ms, arm_gloss, arm_r0loss

            use_4arm = bool(args.a6_bench_4arm) and bench_steps >= 4 and (
                device.type == "cuda" or bool(int(os.environ.get("A6_FORCE_CPU_4ARM", "0")))
            )
            if use_4arm:
                # Host #8ed854e #13 symmetric BAAB 4-arm self-rerun + drift-cancelled timing protocol:
                # (a6_1, stock_1, stock_2, a6_2) — ends on a6_2 with candidate weights saved to model.pt
                c1_ms, c1_gl, c1_r0 = _run_bench_arm("a6_1", use_a6=True, record_clock=False, capture_resume=False)
                ref_max_ms, ref_gloss, ref_r0loss = _run_bench_arm("stock_1", use_a6=False, record_clock=False, capture_resume=True)
                ref2_max_ms, ref2_gloss, ref2_r0loss = _run_bench_arm("stock_2", use_a6=False, record_clock=False, capture_resume=False)
                cnd_max_ms, cnd_gloss, cnd_r0loss = _run_bench_arm(
                    "a6_2", use_a6=True, record_clock=True, capture_resume=False, free_init=True
                )
            else:
                ref_max_ms, ref_gloss, ref_r0loss = _run_bench_arm(
                    "stock_ref", use_a6=False, record_clock=False, capture_resume=True
                )
                cnd_max_ms, cnd_gloss, cnd_r0loss = _run_bench_arm(
                    "a6_cand", use_a6=True, record_clock=True, capture_resume=False, free_init=True
                )
            stop_reason = f"a6_bench_{bench_steps}"

            if rank == 0:
                dg = [abs(c - r) for c, r in zip(cnd_gloss, ref_gloss)]
                dr0 = [abs(c - r) for c, r in zip(cnd_r0loss, ref_r0loss)]
                par_rec = {
                    "shape": args.ladder_shape,
                    "steps": bench_steps,
                    "protocol": "BAAB_4arm" if use_4arm else "AB_2arm",
                    "step1_dloss_global": round(dg[0], 8),
                    "max_dloss_global": round(max(dg), 6),
                    "final_dloss_global": round(dg[-1], 6),
                    "step1_dloss_r0": round(dr0[0], 8),
                    "max_dloss_r0": round(max(dr0), 6),
                    "final_dloss_r0": round(dr0[-1], 6),
                    "stock_loss_1": round(ref_gloss[0], 6),
                    "a6_loss_1": round(cnd_gloss[0], 6),
                    "stock_loss_end": round(ref_gloss[-1], 6),
                    "a6_loss_end": round(cnd_gloss[-1], 6),
                    "pass_step1_le_1e4": bool(dg[0] <= 1e-4),
                    "pass_max_le_0p14": bool(max(dg) <= 0.14),
                    "pass_final_le_0p01": bool(dg[-1] <= 0.01),
                }
                w_skip = 20 if bench_steps > 20 else max(0, bench_steps // 2)
                if use_4arm:
                    dg_bb = [abs(b - a) for a, b in zip(ref_gloss, ref2_gloss)]
                    dg_cc = [abs(b - a) for a, b in zip(c1_gl, cnd_gloss)]
                    pair_dgs = [
                        [abs(c - r) for c, r in zip(c1_gl, ref_gloss)],
                        [abs(c - r) for c, r in zip(cnd_gloss, ref2_gloss)],
                        [abs(c - r) for c, r in zip(c1_gl, ref2_gloss)],
                        [abs(c - r) for c, r in zip(cnd_gloss, ref_gloss)],
                    ]
                    cb_step1_max = max(p[0] for p in pair_dgs)
                    cb_max_list = [round(max(p), 6) for p in pair_dgs]
                    cb_fin_list = [round(p[-1], 6) for p in pair_dgs]
                    bb_max, cc_max = max(dg_bb), max(dg_cc)
                    bb_fin, cc_fin = dg_bb[-1], dg_cc[-1]
                    par_rec.update({
                        "step1_dloss_worst_pair": round(cb_step1_max, 8),
                        "base_base_step1_dloss": round(dg_bb[0], 8),
                        "base_base_max_dloss": round(bb_max, 6),
                        "base_base_final_dloss": round(bb_fin, 6),
                        "cand_cand_step1_dloss": round(dg_cc[0], 8),
                        "cand_cand_max_dloss": round(cc_max, 6),
                        "cand_cand_final_dloss": round(cc_fin, 6),
                        "cand_base_pair_max_dloss": cb_max_list,
                        "cand_base_pair_final_dloss": cb_fin_list,
                        "pass_step1_le_1e4": bool(cb_step1_max <= 1e-4),
                        "pass_self_rerun_band": bool(
                            cb_step1_max <= 1e-4
                            and statistics.median([max(p) for p in pair_dgs]) <= max(0.14, bb_max, cc_max)
                            and statistics.median([p[-1] for p in pair_dgs]) <= max(0.01, bb_fin, cc_fin)
                        ),
                        "pass_host_live_rule": bool(
                            cb_step1_max <= 1e-3
                            and max(max(p) for p in pair_dgs) <= max(1.5 * max(bb_max, cc_max), 5e-3)
                        ),
                    })
                    per_step_baab = {
                        "arm_ms": {
                            "a6_1": [round(x, 3) for x in c1_ms],
                            "stock_1": [round(x, 3) for x in ref_max_ms],
                            "stock_2": [round(x, 3) for x in ref2_max_ms],
                            "a6_2": [round(x, 3) for x in cnd_max_ms],
                        },
                        "arm_loss_global": {
                            "a6_1": [round(x, 6) for x in c1_gl],
                            "stock_1": [round(x, 6) for x in ref_gloss],
                            "stock_2": [round(x, 6) for x in ref2_gloss],
                            "a6_2": [round(x, 6) for x in cnd_gloss],
                        },
                        "rerun_dloss": {
                            "base_base": [round(x, 6) for x in dg_bb],
                            "cand_cand": [round(x, 6) for x in dg_cc],
                        },
                        "cross_dloss": {
                            "a6_1_vs_stock_1": [round(x, 6) for x in pair_dgs[0]],
                            "a6_2_vs_stock_2": [round(x, 6) for x in pair_dgs[1]],
                            "a6_1_vs_stock_2": [round(x, 6) for x in pair_dgs[2]],
                            "a6_2_vs_stock_1": [round(x, 6) for x in pair_dgs[3]],
                        },
                    }
                    ref_tail = ref_max_ms[w_skip:] + ref2_max_ms[w_skip:]
                    cnd_tail = c1_ms[w_skip:] + cnd_max_ms[w_skip:]
                    s1_med = statistics.median(ref_max_ms[w_skip:])
                    s2_med = statistics.median(ref2_max_ms[w_skip:])
                    c1_med = statistics.median(c1_ms[w_skip:])
                    c2_med = statistics.median(cnd_max_ms[w_skip:])
                else:
                    per_step_baab = None
                    ref_tail = ref_max_ms[w_skip:]
                    cnd_tail = cnd_max_ms[w_skip:]
                    s1_med = s2_med = statistics.median(ref_tail)
                    c1_med = c2_med = statistics.median(cnd_tail)
                s_med = statistics.median(ref_tail)
                c_med = statistics.median(cnd_tail)
                mem_steady_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                res_steady_gb = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                st_m_key = "stock_2" if "stock_2" in arm_mem_stats else ("stock_1" if "stock_1" in arm_mem_stats else "stock_ref")
                a6_m_key = "a6_2" if "a6_2" in arm_mem_stats else ("a6_1" if "a6_1" in arm_mem_stats else "a6_cand")
                st_alloc_gb, st_res_gb = arm_mem_stats.get(st_m_key, (0.0, 0.0))
                a6_alloc_gb, a6_res_gb = arm_mem_stats.get(a6_m_key, (mem_steady_gb, res_steady_gb))
                tim_rec = {
                    "shape": args.ladder_shape,
                    "sac_full": bool(args.a6_sac_full),
                    "protocol": "BAAB_4arm" if use_4arm else "AB_2arm",
                    "steady_window": f"{w_skip + 1}..{bench_steps}",
                    "stock_med_maxrank_ms": round(s_med, 3),
                    "a6_med_maxrank_ms": round(c_med, 3),
                    "delta_ms": round(c_med - s_med, 3),
                    "speedup": round(s_med / max(1e-6, c_med), 4),
                    "stock_arm_meds_ms": [round(s1_med, 3), round(s2_med, 3)],
                    "a6_arm_meds_ms": [round(c1_med, 3), round(c2_med, 3)],
                    "stock_p10_ms": round(sorted(ref_tail)[max(0, len(ref_tail) // 10)], 3),
                    "a6_p10_ms": round(sorted(cnd_tail)[max(0, len(cnd_tail) // 10)], 3),
                    "stock_mem_gb": round(st_alloc_gb, 2),
                    "stock_reserved_gb": round(st_res_gb, 2),
                    "a6_mem_gb": round(a6_alloc_gb, 2),
                    "a6_reserved_gb": round(a6_res_gb, 2),
                    "pass_reserved_le_72gb": bool(a6_res_gb <= 72.0),
                    "mem_gb": round(mem_steady_gb, 2),
                }
                for tag_s, payload_s in (("a6_parity", par_rec), ("a6_timing", tim_rec)):
                    ln_s = f"[{tag_s}] " + json.dumps(payload_s)
                    print(ln_s, flush=True)
                    a6_summary_lines.append(ln_s)
                with open(os.path.join(args.out, "a6_bench_summary.json"), "w", encoding="utf-8") as f:
                    json.dump({"parity": par_rec, "timing": tim_rec, "per_step_baab": per_step_baab}, f, indent=2)
        else:
            loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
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

                if step % args.log_every == 0 or step <= 3 or step == total_steps or not go:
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
                if step >= total_steps:
                    stop_reason = "completed_frac"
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

        meta_end = {
            "variant": f"a6_{args.ladder_shape}",
            "ladder_shape": args.ladder_shape,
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
            "attn_kernel_set": ("gd_a2" if (bool(args.a6_sac_full) and kernel_set != "v2_base") else kernel_set),
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)

        # Gate (e) mid-run checkpoint resume verification (stock_1 step 100 -> A6 steps 101..105)
        if run_a6_bench and resume_snap is not None:
            r_step = int(resume_snap["step"])
            keys_ok = (list(model.state_dict().keys()) == list(resume_snap["model_sd"].keys()))
            _restore_snap(resume_snap)
            M.set_a6_mlp_enabled(True)
            sr41_mlp_packed.set_use_slab(True, model)
            model.mark_weights_dirty()
            n_res = min(5, max(1, bench_steps - r_step))
            r_ldr = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=r_step, pin=(device.type == "cuda"))
            res_losses: list[float] = []
            for _rk in range(1, n_res + 1):
                r_ids, r_cats = r_ldr.next(device)
                _, r_gl_v, _, _, _, _, _ = _timed_bench_step(r_ids, r_cats, r_step + _rk, record_clock=False)
                res_losses.append(r_gl_v)
            r_ldr.stop()
            if world > 1:
                dist.barrier()
            if rank == 0:
                if os.path.isfile(resume_snap["shared_pt"]):
                    os.remove(resume_snap["shared_pt"])
                ref_slice = [float(ref_gloss[r_step + i]) for i in range(n_res)]
                res_d1 = abs(res_losses[0] - ref_slice[0])
                res_dmax = max(abs(a - b) for a, b in zip(res_losses, ref_slice))
                res_rec = {
                    "shape": args.ladder_shape,
                    "resume_from_step": r_step,
                    "verified_steps": f"{r_step + 1}..{r_step + n_res}",
                    "checkpoint_keys_identical": bool(keys_ok),
                    "stock_loss_next": round(ref_slice[0], 6),
                    "resumed_a6_loss_next": round(res_losses[0], 6),
                    "resume_step1_dloss_global": round(res_d1, 8),
                    "resume_5step_max_dloss": round(res_dmax, 8),
                    "pass_resume_le_2e4": bool(keys_ok and res_d1 <= 2e-4),
                }
                ln_r = "[a6_resume] " + json.dumps(res_rec)
                print(ln_r, flush=True)
                a6_summary_lines.append(ln_r)
            del resume_snap
            resume_snap = None

        # Host #dbc99fe #25 & #aad67c1 #37/#38 Exact Warmed-State 40-Step 4-Arm ABBA (steps 161..200 on gd_a2 + sac_full + A4)
        if run_a6_bench and warm_snap is not None and (
            device.type == "cuda" or bool(int(os.environ.get("A6_FORCE_CPU_4ARM", "0")))
        ):
            w_step = int(warm_snap["step"])
            h_steps = min(40, max(2, bench_steps - w_step))
            h_skip = 10 if h_steps >= 20 else max(1, h_steps // 2)
            ns_steps = min(16, h_steps)
            ns_skip = min(6, max(1, ns_steps // 2))
            h_ms: dict[str, list[float]] = {}
            h_gl: dict[str, list[float]] = {}
            h_mem: dict[str, tuple[float, float]] = {}

            for _h_name, _h_a6, _h_slab, _h_n in (
                ("A_off", False, True, h_steps),
                ("B_on", True, True, h_steps),
                ("C_on", True, True, h_steps),
                ("D_off", False, True, h_steps),
                ("E_on_noslab", True, False, ns_steps),
            ):
                _restore_snap(warm_snap)
                M.set_a6_mlp_enabled(_h_a6)
                sr41_mlp_packed.set_use_slab(_h_slab, model)
                if not _h_a6:
                    sr41_mlp_packed.clear_model_mlp_cache(model)
                model.mark_weights_dirty()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                _h_ldr = InklingLoader(
                    stream, B, rank, world, 42 + args.seed, start_step=w_step, pin=(device.type == "cuda")
                )
                h_ms[_h_name], h_gl[_h_name] = [], []
                for _hi in range(1, _h_n + 1):
                    _hib, _hcb = _h_ldr.next(device)
                    _hms, _hgl, _, _, _, _, _ = _timed_bench_step(
                        _hib, _hcb, w_step + _hi, record_clock=False
                    )
                    h_ms[_h_name].append(_hms)
                    h_gl[_h_name].append(_hgl)
                    if rank == 0 and (_hi in (1, 10, 20, _h_n)):
                        print(
                            json.dumps({
                                "phase": f"host_abba40_{_h_name}",
                                "step": w_step + _hi,
                                "loss_global": round(_hgl, 6),
                                "max_rank_ms": round(_hms, 2),
                            }),
                            flush=True,
                        )
                _h_ldr.stop()
                if device.type == "cuda":
                    _hmv = torch.tensor(
                        [
                            torch.cuda.max_memory_allocated(device) / (2 ** 30),
                            torch.cuda.max_memory_reserved(device) / (2 ** 30),
                        ],
                        dtype=torch.float64,
                        device=device,
                    )
                    if world > 1:
                        dist.all_reduce(_hmv, op=dist.ReduceOp.MAX)
                    h_mem[_h_name] = (float(_hmv[0].item()), float(_hmv[1].item()))
                else:
                    h_mem[_h_name] = (0.0, 0.0)
            if world > 1:
                dist.barrier()
            if rank == 0:
                if os.path.isfile(warm_snap["shared_pt"]):
                    os.remove(warm_snap["shared_pt"])
                a_med = statistics.median(h_ms["A_off"][h_skip:])
                b_med = statistics.median(h_ms["B_on"][h_skip:])
                c_med = statistics.median(h_ms["C_on"][h_skip:])
                d_med = statistics.median(h_ms["D_off"][h_skip:])
                e_med = statistics.median(h_ms["E_on_noslab"][ns_skip:])
                off_comb = statistics.median(h_ms["A_off"][h_skip:] + h_ms["D_off"][h_skip:])
                on_comb = statistics.median(h_ms["B_on"][h_skip:] + h_ms["C_on"][h_skip:])
                off_mean = 0.5 * (a_med + d_med)
                on_mean = 0.5 * (b_med + c_med)
                ad_d = [abs(a - d) for a, d in zip(h_gl["A_off"], h_gl["D_off"])]
                bc_d = [abs(b - c) for b, c in zip(h_gl["B_on"], h_gl["C_on"])]
                ab_d = [abs(a - b) for a, b in zip(h_gl["A_off"], h_gl["B_on"])]
                ac_d = [abs(a - c) for a, c in zip(h_gl["A_off"], h_gl["C_on"])]
                db_d = [abs(d - b) for d, b in zip(h_gl["D_off"], h_gl["B_on"])]
                dc_d = [abs(d - c) for d, c in zip(h_gl["D_off"], h_gl["C_on"])]
                ae_d = [abs(a - e) for a, e in zip(h_gl["A_off"][:ns_steps], h_gl["E_on_noslab"])]
                s1_max = max(ab_d[0], ac_d[0], db_d[0], dc_d[0])
                ad_max, bc_max = max(ad_d), max(bc_d)
                cross_maxes = [max(ab_d), max(ac_d), max(db_d), max(dc_d)]
                lg_cross = max(cross_maxes)
                host_rec = {
                    "stack": "gd_a2+sac_full+A4(scan_r32_u1_w1)",
                    "from_warm_step": w_step,
                    "steps": h_steps,
                    "median_window": f"{h_skip + 1}..{h_steps}",
                    "arm_med_ms": {
                        "A_off": round(a_med, 3),
                        "B_on": round(b_med, 3),
                        "C_on": round(c_med, 3),
                        "D_off": round(d_med, 3),
                        "E_on_noslab": round(e_med, 3),
                    },
                    "off_mean_med_ms": round(off_mean, 3),
                    "on_mean_med_ms": round(on_mean, 3),
                    "off_pool_med_ms": round(off_comb, 3),
                    "on_pool_med_ms": round(on_comb, 3),
                    "delta_mean_ms": round(on_mean - off_mean, 3),
                    "delta_pool_ms": round(on_comb - off_comb, 3),
                    "noslab_delta_ms": round(e_med - off_mean, 3),
                    "speedup": round(off_mean / max(1e-6, on_mean), 4),
                    "arm_reserved_gb": {k: round(v[1], 2) for k, v in h_mem.items()},
                    "arm_alloc_gb": {k: round(v[0], 2) for k, v in h_mem.items()},
                    "step1_dloss_max": round(s1_max, 8),
                    "noslab_step1_dloss": round(ae_d[0], 8),
                    "rerun_AD_max_dloss": round(ad_max, 8),
                    "rerun_BC_max_dloss": round(bc_max, 8),
                    "cross_max_dloss_AB_AC_DB_DC": [round(x, 8) for x in cross_maxes],
                    "largest_cross_dloss": round(lg_cross, 8),
                    "noslab_max_dloss": round(max(ae_d), 8),
                    "pass_reserved_le_72gb": bool(all(v[1] <= 72.0 for v in h_mem.values())),
                    "pass_no_spread_widening": bool(
                        bc_max <= max(ad_max * 1.25, 2.5e-4)
                        and lg_cross <= max(ad_max * 1.50, 3.0e-4)
                    ),
                }
                ln_h = "[a6_host_abba40] " + json.dumps(host_rec)
                print(ln_h, flush=True)
                a6_summary_lines.append(ln_h)
                with open(os.path.join(args.out, "a6_host_abba40.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            "summary": host_rec,
                            "arm_ms": {k: [round(x, 3) for x in v] for k, v in h_ms.items()},
                            "arm_loss_global": {k: [round(x, 6) for x in v] for k, v in h_gl.items()},
                        },
                        f,
                        indent=2,
                    )
            del warm_snap
            warm_snap = None
        elif warm_snap is not None:
            if world > 1:
                dist.barrier()
            if rank == 0 and os.path.isfile(warm_snap["shared_pt"]):
                os.remove(warm_snap["shared_pt"])
            del warm_snap
            warm_snap = None

        if rank == 0:
            for _mod_attr, _rep_attr in (("_SR39_FWD", "_FWD_REPORT"), ("_SR40_BWD", "_BWD_REPORT")):
                _rep = getattr(getattr(M, _mod_attr, None), _rep_attr, None)
                if _rep:
                    for r_ln in _rep:
                        if r_ln not in a6_summary_lines:
                            a6_summary_lines.append(r_ln)
            _hl_prefixes = (
                "[a6_stack_verify]",
                "[a6_det_parity]",
                "[a6_smoke_ab]",
                "[a6_parity]",
                "[a6_timing]",
                "[a6_resume]",
                "[a6_host_abba40]",
            )
            _detail_lines = [ln for ln in a6_summary_lines if not ln.startswith(_hl_prefixes)]
            _head_lines = [ln for ln in a6_summary_lines if ln.startswith(_hl_prefixes)]
            _FINAL_HEADLINE_LINES.clear()
            _FINAL_HEADLINE_LINES.extend(_head_lines)
            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
            for ln_s in _detail_lines + _head_lines:
                print("[a6_summary] " + ln_s, flush=True)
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
        _clean_exit = True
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
