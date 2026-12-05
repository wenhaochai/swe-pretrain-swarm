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
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import sr64_startup_compile as SC

_jit_root = SC.setup_jit_env()

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
import json
import math
import queue
import shutil
import tempfile
import threading
import time
import warnings

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

SC.configure_inductor_post_import()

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
import sr62_a11_bench
import sr62_a11_pipeline as A11
import sr63_cuda_graphs as CG
import test_a11_fp32
import test_sr63_cuda_graphs

# Unified Area A11 (Part A + Part B + Part C v7) 4-shape 4-arm ABBA 200-step benchmark + live resume check.
A11_BENCH_SHAPES_DEFAULT = os.environ.get("NANOTB_A11_BENCH_SHAPES", "130m,300m,520m,1_2b")
A11_BENCH_STEPS_DEFAULT = int(os.environ.get("NANOTB_A11_BENCH_STEPS", "200"))
A11_MAX_STEPS_DEFAULT = int(os.environ.get("NANOTB_MAX_STEPS", "450"))
A11_RUN_VERIFY_DEFAULT = int(os.environ.get("NANOTB_A11_VERIFY", "1"))
A11_CUDA_GRAPHS_CKPT_DEFAULT = int(os.environ.get("NANOTB_CUDA_GRAPHS_CKPT", "1"))

LADDER_SHAPES = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, batch=16, micro=2, act_ckpt=0, qk_l2_clip=16.0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, batch=16, micro=2, act_ckpt=0, qk_l2_clip=16.0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, batch=32, micro=1, act_ckpt=0, qk_l2_clip=16.0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, batch=32, micro=1, act_ckpt=1, qk_l2_clip=16.0),
}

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
    ap.add_argument("--cuda_graphs", type=int, default=1)
    ap.add_argument("--cuda_graphs_ckpt", type=int, default=A11_CUDA_GRAPHS_CKPT_DEFAULT)
    ap.add_argument("--a11_verify", type=int, default=A11_RUN_VERIFY_DEFAULT)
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
    ap.add_argument("--shape", default="", choices=["", "130m", "300m", "520m", "1_2b", "1.2b"])
    ap.add_argument("--max_steps", type=int, default=A11_MAX_STEPS_DEFAULT)
    ap.add_argument("--a11_bench_shapes", default=A11_BENCH_SHAPES_DEFAULT)
    ap.add_argument("--a11_bench_steps", type=int, default=A11_BENCH_STEPS_DEFAULT)
    return ap.parse_args()


def apply_shape_preset(args, shape_name: str):
    if not shape_name:
        return args
    key = str(shape_name).strip().lower().replace(".", "_")
    spec = LADDER_SHAPES[key]
    for k, v in spec.items():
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
        if self._thr is not None and self._thr.is_alive():
            self._thr.join(timeout=2.0)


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


def _run_rank0_checked(fn, world: int, rank: int, tag: str):
    """Runs `fn()` on rank 0, prints traceback on failure, and always reaches `broadcast_object_list`."""
    ok_res = [True, None, ""]
    if rank == 0:
        try:
            ok_res[1] = fn()
        except Exception as exc:
            import traceback

            print(f"[{tag}] rank-0 error:\n{traceback.format_exc()}", file=sys.stderr, flush=True)
            ok_res = [False, None, f"{type(exc).__name__}: {exc}"]
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(ok_res, src=0)
    if not ok_res[0]:
        raise RuntimeError(f"[{tag}] failed on rank 0: {ok_res[2]}")
    return ok_res[1]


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

    def _write_ckpt():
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

    _run_rank0_checked(_write_ckpt, world=world, rank=rank, tag="save_checkpoint")


def main():
    t_proc0 = time.perf_counter()
    args = parse()
    SC.apply_shape_preset(args, sys.argv[1:])
    use_cuda = torch.cuda.is_available()
    backend = "nccl" if use_cuda else "gloo"
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_ddp:
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    cpu_pg = dist.new_group(backend="gloo") if (use_ddp and use_cuda) else None
    w_flag_cpu = torch.zeros(1, dtype=torch.int32)
    local = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")
        args.seq_len = min(int(args.seq_len), 1024)
        args.batch = min(int(args.batch), max(2, 2 * world))
        args.micro = 1
        args.max_steps = min(int(args.max_steps) if int(args.max_steps) > 0 else 2, 2)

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
    model = None
    opt = None
    clean_exit = False
    try:
        _prev_tmp = tempfile.tempdir
        if SC.ORIG_JUDGE_TMP and os.path.isdir(SC.ORIG_JUDGE_TMP):
            tempfile.tempdir = SC.ORIG_JUDGE_TMP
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
            tempfile.tempdir = _prev_tmp
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        _b_smoke = False
        try:
            _bp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget.json")
            if os.path.isfile(_bp):
                with open(_bp, encoding="utf-8") as _fb:
                    _b_smoke = bool(json.load(_fb).get("smoke"))
        except Exception:
            _b_smoke = False
        is_smoke_lane = (os.environ.get("NANOTB_SMOKE") == "1") or _b_smoke
        if is_smoke_lane:
            hard_wall_s = 395.0
            wall_stop_s = 355.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
            wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
            wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))

        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)

        if device.type == "cuda" and int(args.a11_verify):
            def _do_verify():
                t_ver0 = time.perf_counter()
                test_a11_fp32.verify_gpu_quick(device)
                cg_ver = test_sr63_cuda_graphs.verify_gpu_quick(device)
                print(
                    f"[a11_verify] PASS Part A+B+C fp32+bf16 fwd+bwd + CUDAGraph + bounds/far/loader ({time.perf_counter() - t_ver0:.2f}s) {cg_ver}",
                    flush=True,
                )

            _run_rank0_checked(_do_verify, world=world, rank=rank, tag="a11_verify")

        bench_records = []
        bench_list = [s.strip() for s in str(args.a11_bench_shapes).split(",") if s.strip()]
        if bench_list and device.type == "cuda" and (not is_smoke_lane) and T == 32768:
            import types

            t_hooks = types.SimpleNamespace(
                apply_shape_preset=apply_shape_preset,
                LADDER_SHAPES=LADDER_SHAPES,
                build_model_config=build_model_config,
                ToolCallMTPAdapter=ToolCallMTPAdapter,
                InklingLoader=InklingLoader,
                step_wsd_schedule=step_wsd_schedule,
                compute_aux_schedules=compute_aux_schedules,
            )
            for sh_name in bench_list:
                go_sh = torch.tensor(
                    [1 if (rank == 0 and (time.perf_counter() - t_proc0) < (wall_stop_s - 180.0)) else 0],
                    dtype=torch.int32,
                    device=device,
                )
                if world > 1:
                    dist.broadcast(go_sh, src=0)
                if int(go_sh.item()) == 0:
                    break
                rec_b = sr62_a11_bench.run_shape_pair(
                    t_hooks,
                    sh_name,
                    args,
                    ctok,
                    stream,
                    phi_arr,
                    canon_lut,
                    device,
                    rank,
                    world,
                    cpu_pg,
                    n_steps=int(args.a11_bench_steps),
                    warmup_timed=20,
                    t_proc0=t_proc0,
                    wall_stop_s=wall_stop_s - 150.0,
                )
                bench_records.append(rec_b)

            def _save_bench_json():
                os.makedirs(args.out, exist_ok=True)
                with open(os.path.join(args.out, "a11_bench.json"), "w", encoding="utf-8") as fb:
                    json.dump(bench_records, fb, indent=2)

            _run_rank0_checked(_save_bench_json, world=world, rank=rank, tag="save_a11_bench")
            torch._dynamo.reset()

        size_tag = str(args.shape).strip().lower().replace(".", "_") if args.shape else "130m"
        kernel_set = M.configure_kernel_set(args.kernel_set, size=size_tag)
        if hasattr(M.inkling_attn_fused, "_GL_STATE"):
            M.inkling_attn_fused._GL_STATE.clear()
        M.inkling_attn_fused._BOUNDS_CACHE.clear()
        M.inkling_attn_fused._BOUNDS_OWNER = (None, None, -1, -1)
        if hasattr(M.inkling_attn_fused, "_BOUNDS_DOC"):
            M.inkling_attn_fused._BOUNDS_DOC = None
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [{}, []]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln]
                    except Exception as exc:
                        import traceback

                        print(
                            f"[select_bwd_impl] fallback ({exc}):\n{traceback.format_exc()}",
                            file=sys.stderr,
                            flush=True,
                        )
                        obj = [{}, []]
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
            pre_cu_mx = getattr(ids_bl, "_a11_micro_cu_mx", None) if A11.ENABLED else None

            for m_i in range(n_micro):
                ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                if pre_cu_mx is not None:
                    cu, mx = pre_cu_mx[m_i]
                else:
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

            args_nll_t = args_nll_sum / args_cnt_sum.clamp(min=1.0)
            args_nll = args_nll_t if A11.ENABLED else float(args_nll_t.item())
            return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

        def _make_loader(start_step: int = 0, pin: bool = True):
            if A11.ENABLED:
                return A11.FastInklingLoader(
                    stream, B, rank, world, 42 + args.seed, start_step=start_step, pin=pin,
                    micro=micro, eos_id=eos_id, window=mcfg["sliding_window_size"], rel_ext=mcfg["rel_extent"],
                    device=device,
                )
            return InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=start_step, pin=pin)

        # Untimed two-phase Rank-0 compile warmup + Super-Segment CUDAGraph capture (`lr=0`), restoring exact initial weights
        t_comp0 = time.perf_counter()
        compile_stats: dict = {}
        sample_ids_2d = None
        if args.compile and device.type == "cuda":
            mtp_opt, compile_stats = SC.run_two_phase_compile_warmup(
                model=model,
                mtp_mod=mtp_mod,
                mtp_flat_buf=mtp_flat_buf,
                make_mtp_opt_fn=_make_mtp_opt,
                opt=opt,
                stream=stream,
                loader_cls=lambda _st, _B, _rk, _wd, _sd, start_step=0, pin=True: _make_loader(
                    start_step=start_step, pin=pin
                ),
                run_step_fn=run_step,
                mcfg=mcfg,
                B=B,
                micro=micro,
                rank=rank,
                world=world,
                seed=args.seed,
                device=device,
                jit_root=_jit_root,
                model_mod=M,
            )
            sample_ids_2d = compile_stats.pop("sample_ids_2d", None)
            compile_s = float(compile_stats["compile_s"])
        else:
            compile_s = round(time.perf_counter() - t_comp0, 2)

        cg_capture_s = 0.0
        cg_segments = 0
        use_cg = bool(args.cuda_graphs and (args.cuda_graphs_ckpt or not mcfg.get("checkpoint_loop", False)))
        if use_cg and device.type == "cuda":
            t_cg0 = time.perf_counter()
            if sample_ids_2d is None:
                tmp_ld = _make_loader(start_step=0, pin=True)
                try:
                    b_ids_tmp, _ = tmp_ld.next(device)
                    sample_ids_2d = b_ids_tmp[:micro].detach().clone()
                    del b_ids_tmp
                finally:
                    tmp_ld.stop()
            if A11.ENABLED:
                sample_cu_mx = A11.build_preseed_cu_gpu(
                    sample_ids_2d,
                    eos_id=eos_id,
                    window=int(mcfg["sliding_window_size"]),
                    rel_ext=int(mcfg["rel_extent"]),
                )
            else:
                sample_cu_mx = M.doc_boundaries(sample_ids_2d, eos_id=eos_id)
            cg_eng = CG.install_graphed_trunk(
                M,
                model,
                opt,
                N_micro=N_micro,
                eos_id=eos_id,
                sample_ids_1d=sample_ids_2d.reshape(-1),
                sample_cu=sample_cu_mx,
            )
            cg_segments = len(cg_eng.segments)
            opt.zero_grads()
            torch.cuda.reset_peak_memory_stats(device)
            cg_capture_s = round(time.perf_counter() - t_cg0, 2)
        del sample_ids_2d

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        torch.manual_seed(133700 + args.seed * 100 + rank)
        np.random.seed(133700 + args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        start_to_clock_s = round(time.perf_counter() - t_proc0, 2)
        startup_non_prep_s = round(start_to_clock_s - float(prep_info.get("prep_total_s", 0.0)), 2)

        pc = model.param_counts()
        tok_step = B * T
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": "v1_130m",
                "shape": size_tag,
                "frac": float(args.frac),
                "prep": {k: v for k, v in prep_info.items() if k != "tmp_dir"},
                "compile_s": compile_s,
                "compile_stats": compile_stats,
                "cuda_graphs": int(bool(args.cuda_graphs and device.type == "cuda")),
                "cg_capture_s": cg_capture_s,
                "cg_segments": cg_segments,
                "start_to_clock_s": start_to_clock_s,
                "startup_non_prep_s": startup_non_prep_s,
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

        loader = _make_loader(start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        step_cap = min(total_steps, int(args.max_steps)) if int(args.max_steps) > 0 else total_steps

        max_ev_steps = min(step_cap, 4096) if device.type == "cuda" else 0
        evs_main = [torch.cuda.Event(enable_timing=True) for _ in range(max_ev_steps + 1)] if max_ev_steps > 0 else []
        cur_stream_main = torch.cuda.current_stream(device) if device.type == "cuda" else None

        with SC.StepTimingAndGcGuard(enabled=(device.type == "cuda")):
            if max_ev_steps > 0:
                evs_main[0].record(cur_stream_main)
            while step < step_cap:
                ids_bl, cats_bl = loader.next(device)
                clock.start()
                loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                go = clock.stop()
                step += 1
                if max_ev_steps > 0 and step <= max_ev_steps:
                    evs_main[step].record(cur_stream_main)
                losses.append(loss)
                n_log += 1

                if step % args.log_every == 0 or step <= 3 or step == step_cap or not go:
                    ls = torch.stack(losses).float().mean().item()
                    args_nll_val = float(args_nll.item()) if isinstance(args_nll, torch.Tensor) else float(args_nll)
                    dt = (time.perf_counter() - t_log) / max(1, n_log)
                    if rank == 0:
                        mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                        rec = {
                            "step": step,
                            "total_steps": total_steps,
                            "tokens": step * tok_step,
                            "loss": round(ls, 6),
                            "args_nll": round(args_nll_val, 6),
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
                if step >= step_cap:
                    stop_reason = "max_steps" if step < total_steps else "completed_frac"
                    break
                if step % (2 if is_smoke_lane else 10) == 0:
                    over = 1 if (rank == 0 and (time.perf_counter() - t_proc0) >= wall_stop_s) else 0
                    if A11.ENABLED and cpu_pg is not None:
                        w_flag_cpu[0] = over
                        if world > 1:
                            dist.broadcast(w_flag_cpu, src=0, group=cpu_pg)
                        stop_wall = bool(int(w_flag_cpu[0]))
                    else:
                        w_flag = torch.tensor([over], dtype=torch.int32, device=device)
                        if world > 1:
                            dist.broadcast(w_flag, src=0)
                        stop_wall = bool(w_flag.item())
                    if stop_wall:
                        stop_reason = "wall_guard"
                        break

        loader.stop()
        loader = None

        median_ms_after_20 = None
        ev_recorded = min(step, max_ev_steps)
        if device.type == "cuda" and ev_recorded > 20:
            torch.cuda.synchronize(device)
            n_t = ev_recorded - 20
            ms_loc = torch.tensor(
                [evs_main[20 + i].elapsed_time(evs_main[21 + i]) for i in range(n_t)],
                dtype=torch.float32,
                device=device,
            )
            if world > 1:
                dist.all_reduce(ms_loc, op=dist.ReduceOp.MAX)
            median_ms_after_20 = round(float(np.median(ms_loc.cpu().numpy())), 2)

        CG.uninstall_graphed_trunk(model, opt)

        meta_end = {
            "variant": "v1_130m",
            "shape": size_tag,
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
            "cuda_graphs": int(bool(args.cuda_graphs and device.type == "cuda")),
            "prep_s": round(float(prep_info.get("prep_total_s", 0.0)), 2),
            "compile_s": round(float(compile_s), 2),
            "cg_capture_s": cg_capture_s,
            "cg_segments": cg_segments,
            "start_to_clock_s": start_to_clock_s,
            "startup_non_prep_s": startup_non_prep_s,
            "median_ms_after_20_max_ranks": median_ms_after_20,
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)
        if rank == 0:
            _a12_mod = getattr(M, "_A12_INFER", None)
            _extra_tc = []
            if _a12_mod is not None and hasattr(_a12_mod, "get_prewarm_triton_dirs"):
                _extra_tc = list(_a12_mod.get_prewarm_triton_dirs())
            elif os.environ.get("NANOTB_A12_PREWARM_DIR"):
                _extra_tc = [os.environ["NANOTB_A12_PREWARM_DIR"]]
            SC.seed_back_to_harness_cache(extra_src_dirs=_extra_tc or None)
            for _rb in bench_records:
                print(
                    "A11_SUMMARY "
                    + json.dumps(
                        {
                            "shape": _rb["shape"],
                            "proto": _rb["protocol"],
                            "steps": _rb["steps_compared"],
                            "stock_ms": _rb["stock_median_ms"],
                            "cand_ms": _rb["cand_median_ms"],
                            "stock_arms": _rb["stock_arm_medians_ms"],
                            "cand_arms": _rb["cand_arm_medians_ms"],
                            "delta_ms": _rb["delta_ms"],
                            "speedup_x": _rb["speedup_x"],
                            "mem_gb": [_rb["stock_peak_mem_gb"], _rb["cand_peak_mem_gb"]],
                            "dL1": round(_rb["step1_abs_dloss"], 6),
                            "dLmax": round(_rb["max_abs_dloss"], 6),
                            "dLend": round(_rb["final_abs_dloss"], 6),
                            "self_max": [_rb["base_self_max_dloss"], _rb["cand_self_max_dloss"]],
                            "resume_dL": round(_rb["resume_switch_abs_dloss"], 6),
                            "ckpt_ok": _rb["ckpt_keys_match"],
                            "cache": _rb["cand_cache_stats"],
                            "partc": _rb.get("partc_compile_stats"),
                            "cg_s": _rb["cg_capture_s"],
                        }
                    ),
                    flush=True,
                )
            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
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
        clean_exit = True
    finally:
        if model is not None:
            CG.uninstall_graphed_trunk(model, opt)
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if not use_ddp and rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
        if clean_exit and use_ddp and dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
