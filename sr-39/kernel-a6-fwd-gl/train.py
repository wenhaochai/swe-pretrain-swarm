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

_orig_tmpdir = os.environ.get("TMPDIR", "")
if _orig_tmpdir and os.path.isdir(_orig_tmpdir):
    os.environ.setdefault("NANOTB_DATA_TMPDIR", _orig_tmpdir)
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
FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
import gc
import json
import math
import queue
import statistics
import sys
import threading
import time
import warnings

import numpy as np
import torch
import torch._inductor.config as _inductor_cfg
import torch.distributed as dist
import torch.nn.functional as F

if hasattr(_inductor_cfg, "cpp_cache_precompile_headers"):
    _inductor_cfg.cpp_cache_precompile_headers = False

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

_A6_HEADLINE_LINES: list[str] = []


def _emit_a6_headline() -> None:
    if _A6_HEADLINE_LINES:
        for hline in _A6_HEADLINE_LINES:
            print("[a6_headline] " + hline, flush=True)


atexit.register(_emit_a6_headline)

from nanotb import clock
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr43_sac_ckpt
import a6_gda2_sacfull_suite

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")


LADDER_PRESETS = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0),
    "1.2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
    "tiny": dict(layers=4, hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32, qk_l2_clip=16.0, batch=2, micro=1, act_ckpt=1, seq_len=512),
}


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
    ap.add_argument("--ladder_shape", default="auto", choices=["auto", "none", "130m", "300m", "520m", "1.2b", "1_2b", "tiny"])
    ap.add_argument("--a6_bench", type=int, default=1)
    ap.add_argument("--a6_preclock_shapes", default="")
    ap.add_argument("--a6_force_cpu_suite", type=int, default=0)
    ap.add_argument("--a6_ladder_sweep", type=int, default=0)
    ap.add_argument("--a6_bench_steps", type=int, default=200)
    ap.add_argument("--a6_baab200", type=int, default=1)
    ap.add_argument("--a6_cand_mode", type=int, default=3)
    ap.add_argument("--ckpt_mode", default="sac_full")
    ap.add_argument("--a6_host_abba", type=int, default=1)
    ap.add_argument("--a6_warm_steps", type=int, default=20)
    ap.add_argument("--a6_arm_steps", type=int, default=40)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET[shape] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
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
        except BaseException as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
            save_err = [f"save_submission_checkpoint failed: {type(exc).__name__}: {exc}"]
    if world > 1:
        dist.broadcast_object_list(save_err, src=0)
    if save_err[0] is not None:
        raise RuntimeError(save_err[0])
    if world > 1:
        dist.barrier()


def _free_cuda_tensors(*objs, keep_ids: set[int] | None = None) -> None:
    seen: set[int] = set(keep_ids) if keep_ids else set()
    wipe_cpu_too = os.environ.get("A6_CPU_TINY_SUITE_TEST") == "1"

    def _walk(x):
        oid = id(x)
        if oid in seen:
            return
        seen.add(oid)
        if isinstance(x, torch.Tensor):
            if x.is_cuda or wipe_cpu_too:
                try:
                    x.data = torch.empty((0,), dtype=x.dtype, device=x.device)
                except BaseException:  # noqa: BLE001
                    pass
        elif isinstance(x, dict):
            for v in list(x.values()):
                _walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                _walk(v)
        elif hasattr(x, "__dict__"):
            for v in list(vars(x).values()):
                _walk(v)

    for o in objs:
        if isinstance(o, torch.nn.Module):
            o.to("cpu")
        _walk(o)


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

    if args.ladder_shape == "auto":
        shape_key = "1_2b" if use_cuda else "130m"
    elif args.ladder_shape == "none":
        shape_key = None
    else:
        shape_key = args.ladder_shape
    if shape_key is not None:
        for k_p, v_p in LADDER_PRESETS[shape_key].items():
            flag = f"--{k_p}"
            if not any(a == flag or a.startswith(flag + "=") for a in sys.argv[1:]):
                setattr(args, k_p, v_p)
    if int(args.hidden) >= 2048 or int(args.head_dim) == 128:
        size_tag = "1_2b"
    elif int(args.hidden) >= 1024:
        size_tag = "520m"
    elif int(args.hidden) >= 768:
        size_tag = "300m"
    else:
        size_tag = "130m"
    if shape_key is None:
        shape_key = size_tag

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
            B=(max(B, 32) if str(args.a6_preclock_shapes).strip() else B),
            rank=rank,
            world=world,
            use_ddp=use_ddp,
            is_cpu_only=(device.type == "cpu"),
        )
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)
        surf_specials = (
            *ctok.special_tokens.values(),
            *getattr(ctok, "system_bodies", {}).values(),
            ctok.bos_id,
            ctok.eos_id,
        )
        surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)

        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile and device.type == "cuda"))
        inkling_ckpt.MODE = str(args.ckpt_mode)
        inkling_ckpt._PLAN_CACHE.clear()
        sr43_sac_ckpt._SAC_PLAN_CACHE.clear()
        if not use_cuda and not any(a == "--act_ckpt" or a.startswith("--act_ckpt=") for a in sys.argv[1:]):
            args.act_ckpt = 1

        is_smoke_lane = (os.environ.get("NANOTB_SMOKE") == "1") or (float(clock.budget_seconds()) <= 180.0)
        a6_summary_lines: list[str] = []
        preclock_ran = False
        preclock_shapes = [
            s.strip() for s in str(args.a6_preclock_shapes).split(",") if s.strip() and s.strip() != shape_key
        ]
        if (
            preclock_shapes
            and bool(args.a6_bench)
            and (not is_smoke_lane)
            and (device.type == "cuda" or bool(args.a6_force_cpu_suite))
        ):
            import a6_ddp_4shape_suite

            pre_reserve_s = max(float(args.wall_reserve_s), 900.0) if device.type == "cuda" else float(args.wall_reserve_s)
            preclock_wall_stop_s = max(
                60.0, float(os.environ.get("NANOTB_BUDGET_SECONDS") or 9000.0) - pre_reserve_s
            )
            suite_lines = a6_ddp_4shape_suite.run_preclock_ddp_shapes(
                shape_names=preclock_shapes,
                presets=LADDER_PRESETS,
                args=args,
                ctok=ctok,
                stream=stream,
                eos_id=eos_id,
                phi_arr=phi_arr,
                surf_rows_all=surf_rows_all,
                build_model_config=build_model_config,
                InklingLoader=InklingLoader,
                ToolCallMTPAdapter=ToolCallMTPAdapter,
                step_wsd_schedule=step_wsd_schedule,
                compute_aux_schedules=compute_aux_schedules,
                free_cuda_tensors_fn=lambda *xs: _free_cuda_tensors(*xs, keep_ids={id(surf_rows_all)}),
                M=M,
                LEX=LEX,
                OZ=OZ,
                CK=CK,
                inkling_static_sconv=inkling_static_sconv,
                device=device,
                rank=rank,
                world=world,
                t_proc0=t_proc0,
                wall_stop_s=preclock_wall_stop_s,
            )
            a6_summary_lines.extend(suite_lines)
            preclock_ran = True

        kernel_set = M.configure_kernel_set(args.kernel_set, size=size_tag)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [{}, [], None]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln, None]
                    except BaseException as exc:  # noqa: BLE001
                        import traceback
                        traceback.print_exc()
                        sys.stdout.flush()
                        sys.stderr.flush()
                        obj = [{}, [], f"select_bwd_impl failed: {type(exc).__name__}: {exc}"]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if obj[2] is not None:
                    raise RuntimeError(obj[2])
                sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
                if rank == 0:
                    for line in sconv_bwd_lines:
                        print(line, flush=True)
                if bool(args.a6_bench) or is_smoke_lane:
                    smoke_obj = [None]
                    if rank == 0:
                        try:
                            import a6_partA_verify
                            a6_partA_verify.run_smoke_checks(device, args.out, quick_unit_only=True)
                        except BaseException as exc:  # noqa: BLE001
                            import traceback
                            traceback.print_exc()
                            sys.stdout.flush()
                            sys.stderr.flush()
                            smoke_obj = [f"a6_partA_verify failed: {type(exc).__name__}: {exc}"]
                    if world > 1:
                        dist.broadcast_object_list(smoke_obj, src=0)
                    if smoke_obj[0] is not None:
                        raise RuntimeError(smoke_obj[0])
                if getattr(M, "sr39_mlp_fwd_gl", None) is not None and hasattr(M.sr39_mlp_fwd_gl, "select_fwd_impl"):
                    fwd39_obj = [{}, [], None]
                    save_modes = (True, False) if bool(args.act_ckpt) else (True,)
                    if rank == 0:
                        try:
                            ch39, ln39 = M.sr39_mlp_fwd_gl.select_fwd_impl(
                                device,
                                [(N_micro, int(args.hidden), int(args.inter))],
                                save_gu_modes=save_modes,
                                has_packed_modes=(True, False),
                                reps=16,
                            )
                            fwd39_obj = [ch39, ln39, None]
                        except BaseException as exc:  # noqa: BLE001
                            import traceback
                            traceback.print_exc()
                            sys.stdout.flush()
                            sys.stderr.flush()
                            fwd39_obj = [{}, [], f"sr39 select_fwd_impl failed: {type(exc).__name__}: {exc}"]
                    if world > 1:
                        dist.broadcast_object_list(fwd39_obj, src=0)
                    if fwd39_obj[2] is not None:
                        raise RuntimeError(fwd39_obj[2])
                    M.sr39_mlp_fwd_gl.FWD_IMPL.update(fwd39_obj[0])
                    if rank == 0:
                        for line in fwd39_obj[1]:
                            print(line, flush=True)
                            a6_summary_lines.append(line)
                if getattr(M, "sr40_mlp_bwd_gl", None) is not None:
                    bwd40_obj = [{}, [], None]
                    if rank == 0:
                        try:
                            ch40, ln40 = M.sr40_mlp_bwd_gl.select_bwd_impl(
                                device,
                                [(N_micro, int(args.hidden), int(args.inter))],
                                packed_modes=(True,),
                                iters=12,
                            )
                            bwd40_obj = [ch40, ln40, None]
                        except BaseException as exc:  # noqa: BLE001
                            import traceback
                            traceback.print_exc()
                            sys.stdout.flush()
                            sys.stderr.flush()
                            bwd40_obj = [{}, [], f"sr40 select_bwd_impl failed: {type(exc).__name__}: {exc}"]
                    if world > 1:
                        dist.broadcast_object_list(bwd40_obj, src=0)
                    if bwd40_obj[2] is not None:
                        raise RuntimeError(bwd40_obj[2])
                    M.sr40_mlp_bwd_gl.BWD_IMPL.update(bwd40_obj[0])
                    if rank == 0:
                        for line in bwd40_obj[1]:
                            print(line, flush=True)
                            a6_summary_lines.append(line)
                sac_bwd_lines = a6_gda2_sacfull_suite.select_sac_bwd_act_mode(
                    M, device, N_micro, int(args.hidden), int(args.inter), rank, world
                )
                if rank == 0:
                    a6_summary_lines.extend(sac_bwd_lines)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            else:
                inkling_static_sconv.BWD_IMPL.clear()
                if getattr(M, "sr40_mlp_bwd_gl", None) is not None:
                    M.sr40_mlp_bwd_gl.BWD_IMPL.clear()
        if args.compile and device.type == "cuda":
            from torch import _dynamo as _torch_dynamo
            if hasattr(_torch_dynamo.config, "cache_size_limit"):
                _torch_dynamo.config.cache_size_limit = max(64, int(_torch_dynamo.config.cache_size_limit))
            if hasattr(_torch_dynamo.config, "accumulated_cache_size_limit"):
                _torch_dynamo.config.accumulated_cache_size_limit = max(
                    256, int(_torch_dynamo.config.accumulated_cache_size_limit)
                )
            _torch_dynamo.reset()
            M.compile_blocks(all_a6_modes=bool(args.a6_bench or args.a6_host_abba))
            OZ.compile_optim_helpers()

        total_steps = max(1, stream.n // B)
        mcfg = build_model_config(args, ctok)
        model = M.Inkling2Mini(mcfg).to(device)
        model.init_weights(args.seed)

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

        def _reset_train_rng():
            torch.manual_seed(133700 + args.seed * 100 + rank)
            np.random.seed(133700 + args.seed * 100 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        def _global_loss_and_ms(loss_t: torch.Tensor, ms_local: float) -> tuple[float, float]:
            vl = loss_t.detach().float().clone()
            if world > 1:
                dist.all_reduce(vl, op=dist.ReduceOp.AVG)
            vm = torch.tensor([float(ms_local)], dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(vm, op=dist.ReduceOp.MAX)
            return float(vl.item()), float(vm.item())

        is_smoke_lane = (os.environ.get("NANOTB_SMOKE") == "1") or (float(clock.budget_seconds()) <= 180.0)
        force_cpu_suite = bool(int(args.a6_force_cpu_suite))
        run_host_abba = bool(args.a6_host_abba) and ((device.type == "cuda") or force_cpu_suite)
        run_a6_bench = bool(args.a6_bench) and ((device.type == "cuda") or force_cpu_suite) and (not is_smoke_lane)
        cand_mode = int(args.a6_cand_mode)
        baab_untimed: dict | None = None
        ref_losses: list[float] = []
        ref_max_ms: list[float] = []
        ref_folded_keys: list[tuple[str, tuple[int, ...], str]] | None = None
        has_ref_folded = False
        cand_losses: list[float] = []
        cand_max_ms: list[float] = []
        bench_ids_cpu = None
        surf_rows_cpu = surf_rows_all.detach().cpu().clone()

        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights in-place (zero extra RAM/HBM)
        t_comp0 = time.perf_counter()
        if (args.compile and device.type == "cuda") or ((run_a6_bench or run_host_abba) and force_cpu_suite):
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            bench_ids_cpu = b_ids.detach().cpu().clone()

            def _restore_initial():
                nonlocal mtp_opt
                model.init_weights(args.seed)
                LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
                LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
                model.mark_weights_dirty()
                mtp_mod.init_weights(args.seed)
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                opt.reset_from_model()
                opt.zero_grads()
                _reset_train_rng()

            warm_modes = (0, 3) if (run_host_abba or run_a6_bench) else (3,)
            for wm in warm_modes:
                a6_gda2_sacfull_suite._apply_a6_mode_with_sac_choice(M, wm, model=model)
                model.mark_weights_dirty()
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            _restore_initial()

            if run_host_abba:
                host_lines = a6_gda2_sacfull_suite.run_host_abba_and_resume(
                    M=M,
                    inkling_ckpt=inkling_ckpt,
                    model=model,
                    opt=opt,
                    mtp_mod=mtp_mod,
                    mtp_opt=mtp_opt,
                    mtp_flat_buf=mtp_flat_buf,
                    stream=stream,
                    InklingLoader=InklingLoader,
                    run_step=run_step,
                    global_loss_and_ms=_global_loss_and_ms,
                    B=B,
                    seed=int(args.seed),
                    shape_key=shape_key,
                    device=device,
                    rank=rank,
                    world=world,
                    warm_steps=(int(args.a6_warm_steps) if device.type == "cuda" else 1),
                    arm_steps=(int(args.a6_arm_steps) if device.type == "cuda" else 2),
                )
                a6_summary_lines.extend(host_lines)
                _restore_initial()
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

            if run_a6_bench and not run_host_abba:
                # Phase 0: Drift-cancelled ABCD-DCBA full 8-GPU DDP step timing at `shape_key`
                model.train()
                abba_ms: dict[int, list[float]] = {0: [], 1: [], 2: [], 3: []}
                abba_reps = 3 if device.type == "cuda" else 1
                for m_slot in (0, 1, 2, 3, 3, 2, 1, 0):
                    M.set_a6_mode(m_slot)
                    model.mark_weights_dirty()
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    for _ in range(abba_reps):
                        if device.type == "cuda":
                            e0 = torch.cuda.Event(enable_timing=True)
                            e1 = torch.cuda.Event(enable_timing=True)
                            e0.record()
                            ls_tmp, _, _, _ = run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                            e1.record()
                            e1.synchronize()
                            el_ms = e0.elapsed_time(e1)
                        else:
                            t0_ab = time.perf_counter()
                            ls_tmp, _, _, _ = run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                            el_ms = (time.perf_counter() - t0_ab) * 1000.0
                        _, step_max_ms = _global_loss_and_ms(ls_tmp, el_ms)
                        abba_ms[m_slot].append(step_max_ms)
                if rank == 0:
                    m0 = round(statistics.median(abba_ms[0]), 2)
                    m1 = round(statistics.median(abba_ms[1]), 2)
                    m2 = round(statistics.median(abba_ms[2]), 2)
                    m3 = round(statistics.median(abba_ms[3]), 2)
                    abba_obj = {
                        "shape": shape_key,
                        "stock_ms": m0,
                        "sr39_partA_ms": m1,
                        "sr39_sr41_a6ac_ms": m2,
                        "sr39_sr40_sr41_a6abc_ms": m3,
                        "sr39_delta_ms": round(m1 - m0, 2),
                        "a6ac_delta_ms": round(m2 - m0, 2),
                        "a6abc_delta_ms": round(m3 - m0, 2),
                        "a6abc_speedup": round(m0 / max(1e-6, m3), 4),
                    }
                    ln_abba = "[a6_ddp_abba] " + json.dumps(abba_obj)
                    print(ln_abba, flush=True)
                    a6_summary_lines.append(ln_abba)
                _restore_initial()

            if run_a6_bench:
                n_ref_target = min(int(args.a6_bench_steps), total_steps)
                env_wall_s = max(120.0, float(os.environ.get("NANOTB_BUDGET_SECONDS") or 9000.0) - float(args.wall_reserve_s))
                env_wall_stop_s = max(120.0, env_wall_s - 600.0)
                if bool(args.a6_baab200):
                    baab_untimed = a6_gda2_sacfull_suite.run_untimed_baab_arms_and_resume100(
                        M=M,
                        model=model,
                        opt=opt,
                        mtp_mod=mtp_mod,
                        mtp_opt=mtp_opt,
                        mtp_flat_buf=mtp_flat_buf,
                        stream=stream,
                        InklingLoader=InklingLoader,
                        run_step=run_step,
                        global_loss_and_ms=_global_loss_and_ms,
                        restore_initial_fn=_restore_initial,
                        B=B,
                        seed=int(args.seed),
                        cand_mode=cand_mode,
                        n_target=n_ref_target,
                        env_wall_stop_s=env_wall_stop_s,
                        t_proc0=t_proc0,
                        device=device,
                        rank=rank,
                        world=world,
                    )
                    ref_losses = list(baab_untimed["A_1"]["losses"])
                    ref_max_ms = list(baab_untimed["A_1"]["ms"])
                    has_ref_folded = bool(baab_untimed["has_ref_folded"])
                    ref_folded_keys = baab_untimed["ref_folded_keys"]
                else:
                    # Phase 1: Untimed 200-step `seed=0` Stock Reference (`mode 0`)
                    a6_gda2_sacfull_suite._apply_a6_mode_with_sac_choice(M, 0, model=model)
                    model.train()
                    ref_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
                    try:
                        for s_ref in range(1, n_ref_target + 1):
                            r_ids, r_cats = ref_loader.next(device)
                            if device.type == "cuda":
                                e0 = torch.cuda.Event(enable_timing=True)
                                e1 = torch.cuda.Event(enable_timing=True)
                                e0.record()
                                ls_r, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_ref, zero_lr=False)
                                e1.record()
                                e1.synchronize()
                                el_ms_r = e0.elapsed_time(e1)
                            else:
                                t0_r = time.perf_counter()
                                ls_r, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_ref, zero_lr=False)
                                el_ms_r = (time.perf_counter() - t0_r) * 1000.0
                            g_ls_r, g_ms_r = _global_loss_and_ms(ls_r, el_ms_r)
                            ref_losses.append(g_ls_r)
                            ref_max_ms.append(g_ms_r)
                            if rank == 0 and (s_ref <= 3 or s_ref % 50 == 0 or s_ref == n_ref_target):
                                print(json.dumps({"phase": "stock_ref", "step": s_ref, "loss": round(g_ls_r, 6), "max_rank_ms": round(g_ms_r, 2)}), flush=True)
                            if s_ref % 10 == 0:
                                wf_r = torch.tensor(
                                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) >= env_wall_stop_s) else 0],
                                    dtype=torch.int32,
                                    device=device,
                                )
                                if world > 1:
                                    dist.broadcast(wf_r, src=0)
                                if bool(wf_r.item()):
                                    break
                    finally:
                        ref_loader.stop()
                    ref_sd_tmp = opt.export_folded_eval_state_dict(use_ema_slow=False)
                    has_ref_folded = True
                    if rank == 0 and ref_sd_tmp is not None:
                        ref_folded_keys = sorted((k, tuple(v.shape), str(v.dtype)) for k, v in ref_sd_tmp.items())
                    del ref_sd_tmp
                    _restore_initial()
                    if device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(device)

            a6_gda2_sacfull_suite._apply_a6_mode_with_sac_choice(M, cand_mode if run_a6_bench else 3, model=model)
            model.mark_weights_dirty()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        compile_s = round(time.perf_counter() - t_comp0, 2)

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        _reset_train_rng()

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        if is_smoke_lane:
            hard_wall_s = max(600.0, (time.perf_counter() - t_proc0) + 210.0)
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))

        pc = model.param_counts()
        tok_step = B * T
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": f"a6_{shape_key}",
                "shape": shape_key,
                "a6_bench": run_a6_bench,
                "a6_cand_mode": cand_mode if run_a6_bench else 3,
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

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        loop_target_steps = len(ref_losses) if (run_a6_bench and len(ref_losses) > 0) else total_steps

        while step < loop_target_steps:
            ids_bl, cats_bl = loader.next(device)
            if run_a6_bench:
                if device.type == "cuda":
                    e0_c = torch.cuda.Event(enable_timing=True)
                    e1_c = torch.cuda.Event(enable_timing=True)
                    clock.start()
                    e0_c.record()
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                    e1_c.record()
                    e1_c.synchronize()
                    go = clock.stop()
                    el_ms_c = e0_c.elapsed_time(e1_c)
                else:
                    clock.start()
                    t0_c = time.perf_counter()
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                    el_ms_c = (time.perf_counter() - t0_c) * 1000.0
                    go = clock.stop()
                g_ls_c, g_ms_c = _global_loss_and_ms(loss, el_ms_c)
                cand_losses.append(g_ls_c)
                cand_max_ms.append(g_ms_c)
            else:
                clock.start()
                loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                go = clock.stop()
            step += 1
            losses.append(loss)
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == loop_target_steps or not go:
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
            if step >= loop_target_steps:
                stop_reason = "a6_bench_200" if run_a6_bench else "completed_frac"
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

        b1_alloc_gb, b1_resv_gb = a6_gda2_sacfull_suite._global_peak_mem_gb(device, world)
        gate_e_300m_ok = None
        if run_a6_bench and has_ref_folded:
            cand_sd_tmp = opt.export_folded_eval_state_dict(use_ema_slow=False)
            if rank == 0 and cand_sd_tmp is not None and ref_folded_keys is not None:
                cand_folded_keys = sorted((k, tuple(v.shape), str(v.dtype)) for k, v in cand_sd_tmp.items())
                gate_e_300m_ok = bool(cand_folded_keys == ref_folded_keys)
            del cand_sd_tmp

        if run_a6_bench and rank == 0 and cand_losses and ref_losses:
            baab_curves = None
            if baab_untimed is not None:
                ln_baab, baab_curves = a6_gda2_sacfull_suite.summarize_baab200(
                    shape_key=shape_key,
                    ckpt_mode=str(getattr(inkling_ckpt, "MODE", "")),
                    cand_mode=cand_mode,
                    untimed=baab_untimed,
                    b1_losses=cand_losses,
                    b1_ms=cand_max_ms,
                    b1_alloc_gb=b1_alloc_gb,
                    b1_resv_gb=b1_resv_gb,
                    folded_keys_ok=gate_e_300m_ok,
                )
                print(ln_baab, flush=True)
                a6_summary_lines.append(ln_baab)
            n_cmp = min(len(cand_losses), len(ref_losses))
            diffs = [abs(cand_losses[i] - ref_losses[i]) for i in range(n_cmp)]
            warm_k = 20 if n_cmp > 25 else 0
            ref_med_ms = statistics.median(ref_max_ms[warm_k:n_cmp])
            cand_med_ms = statistics.median(cand_max_ms[warm_k:n_cmp])
            p200 = {
                "shape": shape_key,
                "cand_mode": cand_mode,
                "steps_compared": n_cmp,
                "step1_abs_dloss": round(diffs[0], 7),
                "max_abs_dloss": round(max(diffs), 6),
                "final_abs_dloss": round(diffs[-1], 6),
                "gate_b_pass": bool(diffs[0] <= 1e-4 and max(diffs) <= 0.14 and diffs[-1] <= 0.01),
                "gate_e_folded_keys_exact": gate_e_300m_ok,
                "stock_med_ms_after20": round(ref_med_ms, 2),
                "cand_med_ms_after20": round(cand_med_ms, 2),
                "delta_ms_step": round(cand_med_ms - ref_med_ms, 2),
                "speedup": round(ref_med_ms / max(1e-6, cand_med_ms), 4),
                "peak_alloc_gb": round(b1_alloc_gb, 3),
                "peak_reserved_gb": round(b1_resv_gb, 3),
            }
            ln_p200 = "[a6_parity200] " + json.dumps(p200)
            print(ln_p200, flush=True)
            a6_summary_lines.append(ln_p200)
            try:
                out_json = {
                    "summary": p200,
                    "ref_losses": [round(x, 6) for x in ref_losses[:n_cmp]],
                    "cand_losses": [round(x, 6) for x in cand_losses[:n_cmp]],
                    "ref_max_ms": [round(x, 2) for x in ref_max_ms[:n_cmp]],
                    "cand_max_ms": [round(x, 2) for x in cand_max_ms[:n_cmp]],
                }
                if baab_curves is not None:
                    out_json["baab200"] = baab_curves
                with open(os.path.join(args.out, "a6_parity200.json"), "w", encoding="utf-8") as f_p:
                    json.dump(out_json, f_p, indent=2)
            except OSError:
                pass

        a6_gda2_sacfull_suite._apply_a6_mode_with_sac_choice(M, 3, model=model)
        meta_end = {
            "variant": f"a6_{shape_key}",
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
            print(f"[a6_ckpt_done] elapsed_s={time.perf_counter() - t_proc0:.2f}", flush=True)

        if run_a6_bench and bool(args.a6_ladder_sweep) and (not preclock_ran) and bench_ids_cpu is not None:
            run_lad = torch.tensor(
                [1 if (rank == 0 and (time.perf_counter() - t_proc0) + 180.0 < wall_stop_s) else 0],
                dtype=torch.int32,
                device=device,
            )
            if world > 1:
                dist.broadcast(run_lad, src=0)
            if bool(run_lad.item()):
                _free_cuda_tensors(opt, mtp_opt, mtp_mod, ce_ws, mtp_ws, gW_acc, model)
                gc.collect()
                torch.cuda.empty_cache()
                import a6_ladder_bench
                lad_lines = a6_ladder_bench.run_ladder_bench(
                    M,
                    LEX,
                    inkling_static_sconv,
                    args,
                    ctok,
                    build_model_config,
                    surf_rows_cpu.to(device),
                    bench_ids_cpu.to(device),
                    eos_id,
                    device,
                    rank,
                    world,
                    args.out,
                )
                a6_summary_lines.extend(lad_lines)

        if rank == 0:
            if getattr(M, "sr39_mlp_fwd_gl", None) is not None:
                for rline in M.sr39_mlp_fwd_gl._FWD_REPORT:
                    print(rline, flush=True)
            for sline in a6_summary_lines:
                print("[a6_summary] " + sline, flush=True)
                _A6_HEADLINE_LINES.append(sline)
            _A6_HEADLINE_LINES.append("TRAIN_DONE " + json.dumps(meta_end))
            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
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


if __name__ == "__main__":
    main()
