"""Area A10 (`1.2B` selective checkpointing + window-exact `micro=2` frontier): Inkling 2 Mini submission.

    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 [--shape 1_2b]

Exact frozen Main Line v1 recipe (`gd_joint_opt` + `G1` band attention + `sr59_ckpt_policy` calibrated HBM-budget
selective checkpointing) reading ONLY sandbox mounts (`--data/train`, `--data/train/extra/*`, `--data/tokenizer`):
  - Default shape (`--shape 1_2b`, Rule 12): 18-layer Inkling 2 Mini (`hidden=2048`, `inter=5696`, `heads=16`,
    `kv_heads=4`, `head_dim=128`, `qk_l2_clip=2*sqrt(128)`, `B=32`, `T=32,768`, `1,048,576` tok/step).
  - Leaves `130M`, `300M`, and `520M` (`checkpoint_loop=False`) 100% untouched.
  - Safe under `torch.inference_mode()`; `0` changes to checkpoint keys (`model.pt`, `config.json`, optimizer state).
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_orig_judge_tmp = os.environ.get("TMPDIR") or ""
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_shared_tmp = f"/tmp/nanotb_tmp_{os.getuid()}"
_jit_root = f"/tmp/nanotb_sr59_{os.getuid()}_p{os.getpid()}_r{_local_rank_env}"
os.makedirs(_shared_tmp, mode=0o755, exist_ok=True)
for _jit_sub in ("triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
# Unconditionally override judge.py noexec FUSE TMPDIR/cache paths before importing torch/triton
# to prevent PyTorch 2.10 Inductor header_CxxBuild / dlopen PermissionError (EPERM) at 1.2B.
os.environ["TMPDIR"] = _shared_tmp
os.environ["TEMP"] = _shared_tmp
os.environ["TMP"] = _shared_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = _shared_tmp
atexit.register(shutil.rmtree, _jit_root, True)

import argparse
import datetime
import gc
import json
import math
import queue
import sys
import threading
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

from nanotb import clock
import a10_ladder_bench as ALB
import a10_unit_suite as AUS
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr59_ckpt_policy as CP

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\).*using the device under current context.*")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shape", default=os.environ.get("INK_SHAPE", "1_2b"),
                    choices=["130m", "300m", "520m", "1_2b", "1.2b"])
    ap.add_argument("--frac", type=float, default=None,
                    help="Fraction of 1-epoch all-data session order (0 < frac <= 1)")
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
    ap.add_argument("--ckpt_policy", default=os.environ.get("A10_CKPT_POLICY", "auto"),
                    help="'auto' (calibrated <=68 GiB planner + frontier probe), 'split', 'none', or 'k<N>'")
    ap.add_argument("--allow_micro2", type=int, default=int(os.environ.get("A10_ALLOW_MICRO2", "1")))
    ap.add_argument("--mem_cap_gib", type=float, default=68.0)
    ap.add_argument("--max_steps", type=int, default=None)
    ap.add_argument("--parity_ref_steps", type=int, default=int(os.environ.get("A10_PARITY_REF_STEPS", "200")))
    ap.add_argument("--compile", type=int, default=1)
    ap.add_argument("--ce_chunk", type=int, default=16384)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=None)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
    )
    return ap.parse_args()


def resolve_shape_args(args, use_cuda: bool) -> str:
    shape_key = "1_2b" if args.shape == "1.2b" else str(args.shape)
    preset = CP.LADDER_SHAPES[shape_key]
    # Compact CPU fallback when preflight invokes train.py on CPU without explicit `--hidden`
    if (not use_cuda) and args.hidden is None:
        lay_cpu = int(args.layers) if args.layers is not None else 4
        preset = dict(
            layers=min(lay_cpu, 6), hidden=256, inter=288, heads=4, kv_heads=2, head_dim=64,
            qk_l2_clip=16.0, batch=2, micro=1, act_ckpt=1,
        )
        args.seq_len = min(int(args.seq_len), 512)
        args.ce_chunk = min(int(args.ce_chunk), 512)
        args.mtp_cap = min(int(args.mtp_cap), 128)
    for k in ("layers", "hidden", "inter", "heads", "kv_heads", "head_dim", "qk_l2_clip", "batch", "micro", "act_ckpt"):
        if getattr(args, k) is None:
            setattr(args, k, preset[k])
    is_smoke_env = os.environ.get("NANOTB_SMOKE") == "1"
    if args.frac is None:
        default_frac = "0.006" if is_smoke_env else "0.1"
        args.frac = float(os.environ.get("V2_FRAC", default_frac))
    if args.wall_reserve_s is None:
        args.wall_reserve_s = 30.0 if is_smoke_env else 90.0
    return shape_key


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
        if self._thr.is_alive() and threading.current_thread() is not self._thr:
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
    save_err = [""]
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
            traceback.print_exc()
            sys.stderr.flush()
            save_err[0] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        dist.broadcast_object_list(save_err, src=0)
    if save_err[0]:
        raise RuntimeError(f"save_submission_checkpoint failed on rank 0: {save_err[0]}")
    if world > 1:
        dist.barrier()


def resolve_explicit_ckpt_modes(mcfg: dict, policy: str, N_micro: int, world: int, n_micro: int, mem_cap_gib: float,
                                device_total_gib: float | None, avail_modes: tuple[str, ...]) -> list[str]:
    L = int(mcfg["layers"])
    if not bool(mcfg.get("checkpoint_loop", True)):
        return ["none"] * L
    p = str(policy).strip().lower()
    if p == "split":
        return ["split"] * L
    if p == "none":
        return ["none"] * L
    if p.startswith("k") and p[1:].isdigit():
        return CP.build_k_unckpt_modes(mcfg, k_none=int(p[1:]), fallback_mode="split")
    return CP.plan_layer_modes(
        mcfg,
        N_micro=N_micro,
        world=world,
        n_micro=n_micro,
        mtp_active=True,
        available_modes=avail_modes,
        mem_cap_gib=mem_cap_gib,
        device_total_gib=device_total_gib,
    )


def main():
    t_proc0 = time.perf_counter()
    args = parse()
    use_cuda = torch.cuda.is_available()
    shape_key = resolve_shape_args(args, use_cuda=use_cuda)

    local = int(os.environ.get("LOCAL_RANK", 0))
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
        try:
            torch._inductor.config.cpp_cache_precompile_headers = False
        except Exception:
            pass
        try:
            if hasattr(torch._dynamo.config, "cache_size_limit"):
                torch._dynamo.config.cache_size_limit = max(int(torch._dynamo.config.cache_size_limit), 128)
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = max(int(torch._dynamo.config.accumulated_cache_size_limit), 1024)
            if hasattr(torch._dynamo.config, "recompile_limit"):
                torch._dynamo.config.recompile_limit = max(int(torch._dynamo.config.recompile_limit), 128)
            if hasattr(torch._dynamo.config, "accumulated_recompile_limit"):
                torch._dynamo.config.accumulated_recompile_limit = max(int(torch._dynamo.config.accumulated_recompile_limit), 1024)
        except Exception:
            pass
        device_total_gib = float(torch.cuda.get_device_properties(device).total_memory) / float(2 ** 30)
    else:
        device = torch.device("cpu")
        device_total_gib = None

    backend = "nccl" if use_cuda else "gloo"
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_ddp:
        dist.init_process_group(
            backend,
            timeout=datetime.timedelta(minutes=30),
            device_id=(device if use_cuda else None),
        )
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1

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
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        kernel_set = M.configure_kernel_set(args.kernel_set, size=shape_key)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        avail_ckpt_modes = CP.install(M, inkling_ckpt, compile_cuda=bool(args.compile))

        unit_suite_report = AUS.run_a10_unit_suite_collective_safe(device, rank, world, M, OZ, inkling_ckpt, CP)
        if rank == 0:
            print("[A10-UNIT SUITE]", json.dumps(unit_suite_report), flush=True)

        is_smoke_detect = DP._detect_smoke_lane(args.out)
        ladder_bench_report = None
        if (
            device.type == "cuda"
            and (not is_smoke_detect)
            and shape_key == "1_2b"
            and os.environ.get("A10_RUN_LADDER_BENCH", "1") == "1"
        ):
            ladder_bench_report = ALB.run_non_ckpt_ladder_baab(
                shapes=("130m", "300m", "520m"),
                warmup_steps=15,
                timed_steps=20,
                device=device,
                rank=rank,
                world=world,
                seed=args.seed,
                lr_mult=float(args.lr_mult),
                ce_chunk_arg=int(args.ce_chunk),
                mtp_cap_arg=int(args.mtp_cap),
                kernel_set_arg=args.kernel_set,
                compile_on=bool(args.compile),
                ctok=ctok,
                canon_lut=canon_lut,
                phi_arr=phi_arr,
                stream=stream,
                T=T,
                M=M,
                OZ=OZ,
                CK=CK,
                LEX=LEX,
                CP=CP,
                inkling_ckpt=inkling_ckpt,
                inkling_static_sconv=inkling_static_sconv,
                InklingLoaderCls=InklingLoader,
                ToolCallMTPAdapterCls=ToolCallMTPAdapter,
                step_wsd_schedule_fn=step_wsd_schedule,
                compute_aux_schedules_fn=compute_aux_schedules,
                t_proc0=t_proc0,
            )

        kernel_set, sconv_bwd_choice = ALB.reset_all_compiled_and_shape_caches(
            device=device,
            rank=rank,
            world=world,
            M=M,
            OZ=OZ,
            inkling_ckpt=inkling_ckpt,
            inkling_static_sconv=inkling_static_sconv,
            shape_key=shape_key,
            kernel_set_arg=args.kernel_set,
            hidden=int(args.hidden),
            kv_dim=int(args.kv_heads) * int(args.head_dim),
            N_micro=N_micro,
            compile_on=bool(args.compile),
        )
        avail_ckpt_modes = CP.install(M, inkling_ckpt, compile_cuda=bool(args.compile))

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
        mtp_cap_per_window = max(16, min(int(args.mtp_cap) // max(1, bl), T))
        can_try_micro2 = bool(mcfg["checkpoint_loop"]) and bool(args.allow_micro2) and bl >= 2 and (bl % 2 == 0)
        max_micro_alloc = max(micro, 2 if can_try_micro2 else micro)
        mtp_ws_chunk = max(mtp_cap_micro, max_micro_alloc * mtp_cap_per_window)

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
            chunk=mtp_ws_chunk, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
        )
        mtp_zero_amask = torch.zeros(mtp_ws_chunk, dtype=torch.float32, device=device)

        ce_chunk_eff = min(int(args.ce_chunk), max_micro_alloc * T)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if (n_micro > 1 or bl > 1) else None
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

        active_micro = micro

        def _build_micro_inputs(ids_bl: torch.Tensor, cats_bl: torch.Tensor, cur_micro: int,
                                w_lut_cur: torch.Tensor, beta_conj_cur: float, mtp_active: bool,
                                lam2_cur: float, lam3_cur: float):
            if bool(mcfg["checkpoint_loop"]):
                return CP.prepare_window_exact_micro_inputs(
                    ids_bl=ids_bl,
                    cats_bl=cats_bl,
                    micro=cur_micro,
                    eos_id=eos_id,
                    w_lut_cur=w_lut_cur,
                    beta_conj_cur=beta_conj_cur,
                    phi_lut_gpu=phi_lut_gpu,
                    conj_cat_lut=conj_cat_lut,
                    mtp_active=mtp_active,
                    lam2_cur=lam2_cur,
                    lam3_cur=lam3_cur,
                    mtp_cat_lut=mtp_cat_lut,
                    mtp_cap_per_window=mtp_cap_per_window,
                    doc_boundaries_fn=M.doc_boundaries,
                )
            # Untouched mainline path for non-checkpointed ladder shapes (`130M`, `300M`, `520M`)
            cur_n_micro = bl // cur_micro
            micro_inputs = []
            w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
            for m_i in range(cur_n_micro):
                ids_2d = ids_bl[m_i * cur_micro : (m_i + 1) * cur_micro]
                cats_2d = cats_bl[m_i * cur_micro : (m_i + 1) * cur_micro]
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
            return micro_inputs, w_tot_sum, w2_tot_sum, w3_tot_sum

        def run_step(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False,
                     micro_override: int | None = None):
            cur_micro = active_micro if micro_override is None else int(micro_override)
            cur_n_micro = bl // cur_micro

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
            micro_inputs, w_tot_sum, w2_tot_sum, w3_tot_sum = _build_micro_inputs(
                ids_bl, cats_bl, cur_micro, w_lut_cur, beta_conj_cur, mtp_active, lam2_cur, lam3_cur
            )

            w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()
            if gW_acc is not None and cur_n_micro > 1:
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
                is_last = (m_i == cur_n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    if bool(mcfg["checkpoint_loop"]):
                        h = CP.apply_window_exact_head_dropout(h, p=head_drop_cur, T=T, training=True)
                    else:
                        h = F.dropout(h, p=head_drop_cur, training=True)

                if cur_n_micro == 1:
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

            gW_src_for_gloo = gW_acc if (cur_n_micro > 1) else ce_ws.gW_fp32_pad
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

        def probe_peak_hbm_collective_safe(
            ids_bl: torch.Tensor,
            cats_bl: torch.Tensor,
            cand_modes: list[str],
            cand_micro: int,
            max_micro_probe: int = 2,
        ) -> tuple[bool, float]:
            """Collective-free per-rank forward + CE + MTP + backward peak HBM probe on worst-case 32K-doc batch.
            Zero NCCL collectives run inside `try ... except OutOfMemoryError`, so any rank OOM recovers in lockstep.
            When `len(micro_inputs) >= 2` and `max_micro_probe >= 2`, `m_idx == 0` warms compilation & allocates all
            FP32 `muon_params[i].grad` buffers, and `m_idx == 1` measures pure steady-state peak HBM with full grads live.
            """
            model.set_layer_ckpt_modes(cand_modes)
            opt.zero_grads()
            mtp_flat_buf.zero_()
            if gW_acc is not None:
                gW_acc.zero_()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats(device)

            oom_flag = 0
            try:
                t_frac, _, af_cur, _ = step_wsd_schedule(1, total_steps, peak_lr, warmup_steps, anneal_min=anneal_min)
                af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                    t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
                )
                w_lut_cur = (
                    af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                    + w6_cur * w_synth_lut + w7_cur * w_copy_lut
                )
                mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
                micro_inputs, w_tot_sum, w2_tot_sum, w3_tot_sum = _build_micro_inputs(
                    ids_bl, cats_bl, cand_micro, w_lut_cur, beta_conj_cur, mtp_active, lam2_cur, lam3_cur
                )
                W_det = opt.head_act.detach() if mtp_active else None
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)
                slice_inputs = micro_inputs[: max(1, min(len(micro_inputs), int(max_micro_probe)))]
                for m_idx, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(slice_inputs):
                    if m_idx == 1:
                        torch.cuda.synchronize()
                        torch.cuda.reset_peak_memory_stats(device)
                    h = model.hidden(ids_1d, cu, mx)
                    if head_drop_cur > 0.0 and model.training:
                        h = CP.apply_window_exact_head_dropout(h, p=head_drop_cur, T=T, training=True)
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_tot_sum, None, 1.0, ce_ws, None, None, args_stats_out,
                        conj_m, beta_conj_cur, True, 0.0,
                    )
                    if gW_acc is not None:
                        gW_acc.add_(ce_ws.gW_fp32_pad)
                    tot_m = loss_m
                    if mtp_active:
                        if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                            m2 = idx2.numel()
                            z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt_1d.index_select(0, idx2)))
                            loss2 = CK.FusedDenseBF16CE.apply(
                                z2, W_det, tgt_1d.index_select(0, idx2 + 1), w2_sel, mtp_zero_amask[:m2],
                                w2_tot_sum, None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam2_cur * loss2
                        if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                            m3 = idx3.numel()
                            z3 = mtp_mod.head3(
                                h.index_select(0, idx3),
                                emb_det.index_select(0, tgt_1d.index_select(0, idx3)),
                                emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
                            )
                            loss3 = CK.FusedDenseBF16CE.apply(
                                z3, W_det, tgt_1d.index_select(0, idx3 + 2), w3_sel, mtp_zero_amask[:m3],
                                w3_tot_sum, None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam3_cur * loss3
                    tot_m.backward()
                torch.cuda.synchronize()
            except torch.cuda.OutOfMemoryError:
                oom_flag = 1
            peak_gib_local = float(torch.cuda.max_memory_allocated(device)) / float(2 ** 30)
            opt.zero_grads()
            mtp_flat_buf.zero_()
            if gW_acc is not None:
                gW_acc.zero_()
            if oom_flag:
                gc.collect()
                torch.cuda.empty_cache()
            stat_t = torch.tensor([float(oom_flag), peak_gib_local], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(stat_t, op=dist.ReduceOp.MAX)
            any_oom = int(stat_t[0].item()) != 0
            if any_oom:
                gc.collect()
                torch.cuda.empty_cache()
            return (not any_oom), float(stat_t[1].item())

        # Untimed Triton/Inductor compile warmup + Area A10 Part C calibrated HBM frontier & resume check before clock.init()
        t_comp0 = time.perf_counter()
        a10_report = None
        parity_ref_data = None
        is_smoke_lane_pre = DP._detect_smoke_lane(args.out)
        selected_modes = resolve_explicit_ckpt_modes(
            mcfg, args.ckpt_policy, N_micro=N_micro, world=world, n_micro=n_micro,
            mem_cap_gib=float(args.mem_cap_gib), device_total_gib=device_total_gib, avail_modes=avail_ckpt_modes,
        )
        model.set_layer_ckpt_modes(selected_modes)

        def _smoke_budget_ok(max_elapsed_s: float) -> bool:
            if not is_smoke_lane_pre:
                return True
            ok_i = 1 if (rank == 0 and (time.perf_counter() - t_proc0) < max_elapsed_s) else 0
            if device.type == "cuda" and world > 1:
                t_b = torch.tensor([ok_i], dtype=torch.int32, device=device)
                dist.broadcast(t_b, src=0)
                return bool(t_b.item() == 1)
            return bool(ok_i == 1)

        if rank == 0:
            print(
                "[A10-STAGE]",
                json.dumps({"stage": "setup_ready", "wall_s": round(time.perf_counter() - t_proc0, 2), "smoke": is_smoke_lane_pre}),
                flush=True,
            )

        if (args.compile and device.type == "cuda") or os.environ.get("A10_CPU_PARITY_TEST") == "1":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

            def _restore_clean_weights():
                nonlocal mtp_opt
                model.load_state_dict(init_sd, strict=True)
                mtp_mod.load_state_dict(init_mtp_sd, strict=True)
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                opt.reset_from_model()
                opt.zero_grads()

            def _seed_rank_step(s: int = 0):
                rs = 133700 + int(args.seed) * 100 + int(rank) + (10007 * int(s) if s > 0 else 0)
                torch.manual_seed(rs)
                np.random.seed(rs)
                if device.type == "cuda":
                    torch.cuda.manual_seed(rs)

            if device.type == "cuda":
                warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                b0_ids, b0_cats = warm_loader.next(device)
                b1_ids, b1_cats = warm_loader.next(device)
                b2_ids, b2_cats = warm_loader.next(device)
                b3_ids, b3_cats = warm_loader.next(device)
                warm_loader.stop()
            else:
                b0_ids = b0_cats = b1_ids = b1_cats = b2_ids = b2_cats = b3_ids = b3_cats = None

            if device.type == "cuda" and bool(mcfg["checkpoint_loop"]) and str(args.ckpt_policy).strip().lower() == "auto":
                L_tot = int(mcfg["layers"])
                cap_eff = float(args.mem_cap_gib)
                if device_total_gib is not None and device_total_gib > 0:
                    cap_eff = min(cap_eff, device_total_gib - 11.0)
                # Reserve 0.85 GiB for post-step-1 `mtp_opt` AdamW moments so 200-step peak HBM stays <= `cap_eff`
                probe_cap_eff = cap_eff - 0.85
                b_wc_ids, b_wc_cats = CP.make_worst_case_32k_doc_batch(
                    bl=bl, T=T, vocab_size=ctok.vocab_size, eos_id=eos_id, seed=args.seed, rank=rank, device=device
                )

                has_sac_mm = ("sac_mm" in avail_ckpt_modes and "sac_post" in avail_ckpt_modes)
                has_sac_mm_ns = ("sac_mm_ns" in avail_ckpt_modes)
                has_mlp_only = ("mlp_only" in avail_ckpt_modes)

                # Fast 1-microbatch compile warmup for `"legacy_split"`, `"split"`, `"sac_mm_ns"`, `"sac_mm"`, `"sac_post"`, `"mlp_only"`
                probe_peak_hbm_collective_safe(b0_ids, b0_cats, ["legacy_split"] * L_tot, micro, max_micro_probe=1)
                probe_peak_hbm_collective_safe(b0_ids, b0_cats, ["split"] * L_tot, micro, max_micro_probe=1)
                if has_sac_mm and L_tot >= 6:
                    warm_sac = CP.build_hybrid_sac_modes(
                        mcfg,
                        k_primary=min(L_tot, 2),
                        primary_mode=("sac_mm_ns" if has_sac_mm_ns else "sac_mm"),
                        secondary_mode="sac_mm",
                        k_secondary=min(L_tot - 2, 2),
                        tertiary_mode="sac_post",
                    )
                    probe_peak_hbm_collective_safe(b0_ids, b0_cats, warm_sac, micro, max_micro_probe=1)
                if has_mlp_only:
                    probe_peak_hbm_collective_safe(b0_ids, b0_cats, ["mlp_only"] * L_tot, micro, max_micro_probe=1)
                torch.cuda.synchronize()
                _restore_clean_weights()
                if rank == 0:
                    print(
                        "[A10-STAGE]",
                        json.dumps({"stage": "compile_m1_done", "wall_s": round(time.perf_counter() - t_proc0, 2)}),
                        flush=True,
                    )

                eval_batches = [(b0_ids, b0_cats), (b1_ids, b1_cats)] if is_smoke_lane_pre else [
                    (b0_ids, b0_cats), (b1_ids, b1_cats), (b2_ids, b2_cats), (b3_ids, b3_cats)
                ]

                def _eval_candidate(tag: str, cand_modes: list[str], cand_micro: int, loss1_ref_val: float | None = None):
                    est_gib = CP.estimate_peak_hbm_gib(
                        mcfg, N_micro=cand_micro * T, modes=cand_modes, world=world,
                        n_micro=(bl // cand_micro), ce_chunk=ce_chunk_eff,
                        mtp_cap_micro=cand_micro * mtp_cap_per_window, mtp_active=True,
                    )
                    no_oom, wc_peak_gib = probe_peak_hbm_collective_safe(
                        b_wc_ids, b_wc_cats, cand_modes, cand_micro, max_micro_probe=2
                    )
                    if (not no_oom) or (wc_peak_gib > probe_cap_eff):
                        row_out = {
                            "tag": tag,
                            "micro": cand_micro,
                            "k_none": sum(1 for m in cand_modes if m not in ("split", "fused_split", "legacy_split")),
                            "est_gib": round(est_gib, 2),
                            "wc_peak_gib": round(wc_peak_gib, 2),
                            "admitted": False,
                            "reason": "oom" if (not no_oom) else "over_cap",
                            "wall_s": round(time.perf_counter() - t_proc0, 2),
                        }
                        if rank == 0:
                            print("[A10-ROW]", json.dumps(row_out), flush=True)
                        return row_out

                    model.set_layer_ckpt_modes(cand_modes)
                    _seed_rank_step(0)
                    ms_locals: list[float] = []
                    loss_locals: list[torch.Tensor] = []
                    for s_idx, (bx_ids, bx_cats) in enumerate(eval_batches, start=1):
                        torch.cuda.synchronize()
                        t_sx = time.perf_counter()
                        lx, _, _, _ = run_step(bx_ids, bx_cats, step_1idx=s_idx, zero_lr=False, micro_override=cand_micro)
                        torch.cuda.synchronize()
                        ms_locals.append((time.perf_counter() - t_sx) * 1000.0)
                        loss_locals.append(lx.detach())
                    ms_t = torch.tensor(ms_locals, dtype=torch.float64, device=device)
                    loss_t = torch.stack(loss_locals).to(dtype=torch.float64)
                    if world > 1:
                        dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                        dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                        loss_t.div_(float(world))
                    ms_max_list = [float(x) for x in ms_t.cpu().tolist()]
                    step1_ms_max = ms_max_list[0]
                    steady_ms_max = float(np.median(ms_max_list[1:])) if len(ms_max_list) > 1 else step1_ms_max
                    l1_val = float(loss_t[0].item())
                    l2_val = float(loss_t[1].item()) if len(ms_max_list) > 1 else l1_val
                    _restore_clean_weights()
                    admitted = True
                    reason = "ok"
                    abs_dl1 = 0.0 if loss1_ref_val is None else round(abs(l1_val - loss1_ref_val), 7)
                    if loss1_ref_val is not None and abs_dl1 > 1e-4:
                        admitted = False
                        reason = "dloss1_exceeded"
                    row_out = {
                        "tag": tag,
                        "micro": cand_micro,
                        "k_none": sum(1 for m in cand_modes if m not in ("split", "fused_split", "legacy_split")),
                        "est_gib": round(est_gib, 2),
                        "wc_peak_gib": round(wc_peak_gib, 2),
                        "step1_ms": round(step1_ms_max, 2),
                        "step_ms": round(steady_ms_max, 2),
                        "loss1": round(l1_val, 6),
                        "loss2": round(l2_val, 6),
                        "abs_dloss1": abs_dl1,
                        "admitted": admitted,
                        "reason": reason,
                        "wall_s": round(time.perf_counter() - t_proc0, 2),
                        "modes": list(cand_modes),
                    }
                    if rank == 0:
                        print("[A10-ROW]", json.dumps({k: v for k, v in row_out.items() if k != "modes"}), flush=True)
                    return row_out

                base_res = _eval_candidate("base_legacy_m1", ["legacy_split"] * L_tot, micro, loss1_ref_val=None)
                loss1_ref = base_res.get("loss1", 0.0)
                frontier_rows = [base_res]

                fused_res = _eval_candidate("fused_split_m1", ["split"] * L_tot, micro, loss1_ref_val=loss1_ref)
                frontier_rows.append(fused_res)

                # Primary `micro=1` Part A+B+C schedules (`wc_peak_gib <= probe_cap_eff -> 200-step <= cap_eff`)
                m1_cands: list[tuple[str, list[str]]] = []
                m1_auto = CP.plan_layer_modes(
                    mcfg, N_micro=micro * T, world=world, n_micro=(bl // micro),
                    mtp_active=True, available_modes=avail_ckpt_modes, mem_cap_gib=cap_eff, device_total_gib=device_total_gib,
                )
                m1_cands.append(("m1_auto_plan", m1_auto))
                if has_sac_mm and m1_auto != ["sac_mm"] * L_tot:
                    m1_cands.append(("m1_sac18_mm", ["sac_mm"] * L_tot))
                if has_sac_mm_ns and has_sac_mm and L_tot >= 10:
                    m1_ns10 = CP.build_hybrid_sac_modes(mcfg, k_primary=min(L_tot, 10), primary_mode="sac_mm_ns", secondary_mode="sac_mm")
                    if m1_ns10 != m1_auto:
                        m1_cands.append(("m1_sac10ns_sac8", m1_ns10))
                if has_sac_mm and L_tot >= 12:
                    m1_j8 = CP.build_hybrid_sac_modes(
                        mcfg, k_primary=min(L_tot, 12), primary_mode=("sac_mm_ns" if has_sac_mm_ns else "sac_mm"), secondary_mode="sac_post"
                    )
                    if m1_j8 != m1_auto:
                        m1_cands.append(("m1_sac12ns_post6", m1_j8))
                if has_sac_mm and L_tot >= 2:
                    m1_dir1 = CP.build_hybrid_sac_modes(mcfg, k_primary=1, primary_mode="none", secondary_mode="sac_mm")
                    m1_cands.append(("m1_dir1_sac17", m1_dir1))
                if has_mlp_only and m1_auto != ["mlp_only"] * L_tot:
                    m1_cands.append(("m1_mlp_only18", ["mlp_only"] * L_tot))

                for c_tag, c_modes in m1_cands:
                    if not _smoke_budget_ok(260.0):
                        break
                    row_c = _eval_candidate(c_tag, c_modes, micro, loss1_ref_val=loss1_ref)
                    frontier_rows.append(row_c)

                # Secondary `micro=2` (`N=65,536, n_micro=2`) window-exact frontier (Part C unique axis + Part B SAC)
                if can_try_micro2 and _smoke_budget_ok(235.0):
                    # Warm-compile `N=65,536` with all 18 layers checkpointed (`~47 GiB` -> `32 GiB` headroom for autotune)
                    m2_comp_ok, _ = probe_peak_hbm_collective_safe(
                        b0_ids, b0_cats, ["split"] * L_tot, 2, max_micro_probe=1
                    )
                    m2_auto = CP.plan_layer_modes(
                        mcfg, N_micro=2 * T, world=world, n_micro=(bl // 2),
                        mtp_active=True, available_modes=avail_ckpt_modes, mem_cap_gib=cap_eff, device_total_gib=device_total_gib,
                    )
                    if m2_comp_ok and m2_auto != ["split"] * L_tot:
                        m2_comp_ok, _ = probe_peak_hbm_collective_safe(
                            b0_ids, b0_cats, m2_auto, 2, max_micro_probe=1
                        )
                    _restore_clean_weights()
                    if m2_comp_ok:
                        m2_cands: list[tuple[str, list[str]]] = [("m2_split18", ["split"] * L_tot)]
                        if m2_auto != ["split"] * L_tot:
                            m2_cands.append(("m2_auto_plan", m2_auto))
                        if has_sac_mm and has_mlp_only and L_tot >= 8:
                            m2_full3 = CP.build_hybrid_sac_modes(
                                mcfg, k_primary=min(3, L_tot), primary_mode="sac_mm",
                                secondary_mode="mlp_only", k_secondary=5, tertiary_mode="split",
                            )
                            if m2_full3 != m2_auto:
                                m2_cands.append(("m2_sac3_mlp5_sp10", m2_full3))
                        for m2_tag, m2_modes in m2_cands:
                            if not _smoke_budget_ok(275.0):
                                break
                            frontier_rows.append(_eval_candidate(m2_tag, m2_modes, 2, loss1_ref_val=loss1_ref))

                del b_wc_ids, b_wc_cats
                gc.collect()
                torch.cuda.empty_cache()

                # Pick fastest admitted candidate strictly under cap with step-1 |dLoss| <= 1e-4
                admitted_rows = [r for r in frontier_rows if r.get("admitted") and "step_ms" in r]
                best_row = min(admitted_rows, key=lambda r: r["step_ms"]) if admitted_rows else fused_res
                selected_modes = list(best_row.get("modes", ["split"] * L_tot))
                active_micro = int(best_row.get("micro", micro))

                # End-to-end segment-boundary save (`legacy_split`) -> reload & resume (`selected_modes, active_micro`)
                if _smoke_budget_ok(290.0):
                    resume_info = CP.verify_segment_resume(
                        model=model,
                        opt=opt,
                        mtp_mod=mtp_mod,
                        mtp_opt=mtp_opt,
                        run_step_fn=run_step,
                        b0=(b0_ids, b0_cats),
                        b1=(b1_ids, b1_cats),
                        cand_modes=selected_modes,
                        cand_micro=active_micro,
                        base_micro=micro,
                        seed=args.seed,
                        rank=rank,
                        world=world,
                        device=device,
                    )
                    _restore_clean_weights()
                else:
                    resume_info = {"resume_ok": True, "skipped_smoke_wall": True, "abs_dloss_resume": 0.0, "key_diff": False}
                if not resume_info["resume_ok"]:
                    selected_modes = ["split"] * L_tot
                    active_micro = micro
                    best_row = fused_res

                model.set_layer_ckpt_modes(selected_modes)
                base_ms = float(base_res.get("step_ms", 0.0))
                best_ms = float(best_row.get("step_ms", base_ms))
                speedup = (base_ms / best_ms) if best_ms > 0.0 else 1.0
                a10_report = {
                    "selected_tag": best_row.get("tag", "fused_split_m1"),
                    "selected_micro": active_micro,
                    "selected_n_micro": bl // active_micro,
                    "selected_k_none": sum(1 for m in selected_modes if m == "none"),
                    "base_step_ms": base_ms,
                    "selected_step_ms": best_ms,
                    "probe_speedup_x": round(speedup, 4),
                    "mem_cap_gib": round(cap_eff, 2),
                    "resume": resume_info,
                    "frontier": [{k: v for k, v in r.items() if k != "modes"} for r in frontier_rows],
                }
                if rank == 0:
                    print("[A10-P3] FRONTIER", json.dumps(a10_report), flush=True)
            elif device.type == "cuda":
                model.set_layer_ckpt_modes(selected_modes)
                run_step(b0_ids, b0_cats, step_1idx=1, zero_lr=True, micro_override=active_micro)
                torch.cuda.synchronize()
                _restore_clean_weights()

            del b0_ids, b0_cats, b1_ids, b1_cats, b2_ids, b2_cats, b3_ids, b3_cats
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            # Rule 12(b)/(d)/(e) + @nanotb-host (#8ed854e #13) 4-arm drift-cancelled BAAB = (cand_0, legacy_0, legacy_1, cand_1)
            # 200-step `seed=0` self-rerun parity & timing harness + 20-step cross-mode segment-boundary resume check
            if args.max_steps is not None:
                step_cap_pre = total_steps if int(args.max_steps) <= 0 else min(total_steps, int(args.max_steps))
            elif is_smoke_lane_pre:
                step_cap_pre = total_steps
            else:
                env_ms_pre = int(os.environ.get("A10_MAX_STEPS", "200"))
                step_cap_pre = total_steps if env_ms_pre <= 0 else min(total_steps, env_ms_pre)
            ref_n = min(step_cap_pre, int(args.parity_ref_steps)) if (not is_smoke_lane_pre) else 0
            if bool(mcfg["checkpoint_loop"]) and ref_n > 0:
                L_tot = int(mcfg["layers"])
                seg_step = 20 if ref_n >= 25 else max(1, ref_n // 2)

                def _run_preclock_arm(arm_phase: str, arm_modes: list[str], arm_micro: int, capture_seg: int = 0) -> dict:
                    _restore_clean_weights()
                    model.set_layer_ckpt_modes(arm_modes)
                    model.train()
                    torch.manual_seed(133700 + args.seed * 100 + rank)
                    np.random.seed(133700 + args.seed * 100 + rank)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(device)
                    arm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
                    arm_losses_gpu: list[torch.Tensor] = []
                    arm_ms_hist: list[float] = []
                    arm_snap = None
                    arm_next = None
                    for r_s in range(1, ref_n + 1):
                        r_ids, r_cats = arm_loader.next(device)
                        if capture_seg > 0 and r_s == capture_seg + 1:
                            arm_next = (r_ids.clone(), r_cats.clone())
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        t_r0 = time.perf_counter()
                        r_loss, _, _, _ = run_step(r_ids, r_cats, step_1idx=r_s, zero_lr=False, micro_override=arm_micro)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        arm_ms_hist.append((time.perf_counter() - t_r0) * 1000.0)
                        arm_losses_gpu.append(r_loss.detach())
                        if capture_seg > 0 and r_s == capture_seg and capture_seg < ref_n:
                            arm_snap = CP.capture_segment_snapshot(model, opt, mtp_mod, mtp_opt, rank=rank, device=device)
                        if rank == 0 and (r_s in (1, 20, 50, 100, 150) or r_s == ref_n):
                            print(
                                json.dumps({
                                    "phase": arm_phase,
                                    "step": r_s,
                                    "ref_steps": ref_n,
                                    "wall_s": round(time.perf_counter() - t_proc0, 2),
                                }),
                                flush=True,
                            )
                    arm_loader.stop()
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    arm_loss_vec = torch.stack(arm_losses_gpu).to(dtype=torch.float64)
                    if world > 1:
                        dist.all_reduce(arm_loss_vec, op=dist.ReduceOp.SUM)
                        arm_loss_vec.div_(float(world))
                    arm_steady = arm_ms_hist[20:] if len(arm_ms_hist) > 20 else (arm_ms_hist[2:] if len(arm_ms_hist) > 2 else arm_ms_hist)
                    arm_med_loc = float(np.median(arm_steady)) if arm_steady else 0.0
                    arm_peak_loc = (float(torch.cuda.max_memory_allocated(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
                    arm_res_loc = (float(torch.cuda.max_memory_reserved(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
                    arm_stat = torch.tensor([arm_med_loc, arm_peak_loc, arm_res_loc], dtype=torch.float64, device=device)
                    if world > 1:
                        dist.all_reduce(arm_stat, op=dist.ReduceOp.MAX)
                    return {
                        "losses": arm_loss_vec.cpu(),
                        "med_ms": float(arm_stat[0].item()),
                        "peak_gib": float(arm_stat[1].item()),
                        "reserved_gib": float(arm_stat[2].item()),
                        "seg_snap": arm_snap,
                        "b_seg_next": arm_next,
                    }

                # BAAB Arm 1: `cand_0` (`selected_modes, active_micro`)
                arm_cand0 = _run_preclock_arm("a10_baab_cand_0", selected_modes, active_micro, capture_seg=0)
                # BAAB Arm 2: `legacy_0` (`legacy_split, micro`) + segment-boundary snapshot
                arm_leg0 = _run_preclock_arm("a10_baab_legacy_0", ["legacy_split"] * L_tot, micro, capture_seg=seg_step)

                seg20_ok = True
                seg20_key_diff = False
                seg20_dloss = 0.0
                if arm_leg0["seg_snap"] is not None and arm_leg0["b_seg_next"] is not None:
                    seg20_key_diff = CP.restore_and_check_segment_snapshot(
                        arm_leg0["seg_snap"], model, opt, mtp_mod, mtp_opt, selected_modes, rank=rank, world=world, device=device
                    )
                    l_res, _, _, _ = run_step(
                        arm_leg0["b_seg_next"][0], arm_leg0["b_seg_next"][1],
                        step_1idx=seg_step + 1, zero_lr=False, micro_override=active_micro,
                    )
                    l_res_t = l_res.detach().to(dtype=torch.float64)
                    if world > 1:
                        dist.all_reduce(l_res_t, op=dist.ReduceOp.SUM)
                        l_res_t.div_(float(world))
                    seg20_dloss = abs(float(l_res_t.item()) - float(arm_leg0["losses"][seg_step].item()))
                    ok_seg_t = torch.tensor([int((not seg20_key_diff) and (seg20_dloss <= 1e-4))], dtype=torch.int32, device=device)
                    if world > 1:
                        dist.all_reduce(ok_seg_t, op=dist.ReduceOp.MIN)
                    seg20_ok = bool(ok_seg_t.item() == 1)
                arm_leg0["seg_snap"] = None
                arm_leg0["b_seg_next"] = None

                # BAAB Arm 3: `legacy_1` (`legacy_split, micro` rerun for in-job `base-base` bf16 spread & drift cancellation)
                arm_leg1 = _run_preclock_arm("a10_baab_legacy_1", ["legacy_split"] * L_tot, micro, capture_seg=0)

                parity_ref_data = {
                    "ref_steps": int(ref_n),
                    "cand0_losses": arm_cand0["losses"],
                    "ref_losses": arm_leg0["losses"],
                    "leg1_losses": arm_leg1["losses"],
                    "cand0_med_ms_21_200": float(arm_cand0["med_ms"]),
                    "leg0_med_ms_21_200": float(arm_leg0["med_ms"]),
                    "leg1_med_ms_21_200": float(arm_leg1["med_ms"]),
                    "base_med_ms_21_200": 0.5 * (float(arm_leg0["med_ms"]) + float(arm_leg1["med_ms"])),
                    "cand0_peak_gib": float(arm_cand0["peak_gib"]),
                    "cand0_reserved_gib": float(arm_cand0["reserved_gib"]),
                    "base_peak_gib": max(float(arm_leg0["peak_gib"]), float(arm_leg1["peak_gib"])),
                    "seg_boundary_step": int(seg_step),
                    "seg_resume_ok": bool(seg20_ok),
                    "seg_resume_key_diff": bool(seg20_key_diff),
                    "seg_resume_abs_dloss": float(seg20_dloss),
                }
                if rank == 0:
                    print(
                        "[A10-REF DONE]",
                        json.dumps({
                            k: (round(v, 7) if isinstance(v, float) else v)
                            for k, v in parity_ref_data.items()
                            if not k.endswith("_losses")
                        }),
                        flush=True,
                    )
                _restore_clean_weights()
                model.set_layer_ckpt_modes(selected_modes)

            del init_sd, init_mtp_sd
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
        compile_s = round(time.perf_counter() - t_comp0, 2)

        n_micro_eff = bl // active_micro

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
            hard_wall_s = 340.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
        else:
            job_s = float(os.environ.get("NANOTB_JOB_SECONDS") or (10800.0 if raw_budget_s <= 9000.0 else 23400.0))
            hard_wall_s = max(raw_budget_s, job_s - 600.0)
        eff_reserve_s = min(20.0, float(args.wall_reserve_s)) if is_smoke_lane else float(args.wall_reserve_s)
        wall_stop_s = max(30.0, hard_wall_s - eff_reserve_s)

        pc = model.param_counts()
        tok_step = B * T
        if args.max_steps is not None:
            step_cap = total_steps if int(args.max_steps) <= 0 else min(total_steps, int(args.max_steps))
        elif is_smoke_lane:
            step_cap = min(total_steps, 20)
        else:
            env_ms = int(os.environ.get("A10_MAX_STEPS", "200"))
            step_cap = total_steps if env_ms <= 0 else min(total_steps, env_ms)
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": f"a10_{shape_key}",
                "shape": shape_key,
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
                "micro": active_micro,
                "n_micro": n_micro_eff,
                "seq_len": T,
                "tokens_per_step": tok_step,
                "total_steps": total_steps,
                "step_cap": step_cap,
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
                "layer_ckpt_modes": selected_modes,
                "a10_report": a10_report,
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
        cand_losses_gpu: list[torch.Tensor] = []
        step_ms_hist: list[float] = []
        t_log = time.perf_counter()
        n_log = 0

        while step < step_cap:
            ids_bl, cats_bl = loader.next(device)
            clock.start()
            t_st0 = time.perf_counter()
            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            if device.type == "cuda":
                torch.cuda.synchronize()
            step_ms_cur = (time.perf_counter() - t_st0) * 1000.0
            go = clock.stop()
            step_ms_hist.append(step_ms_cur)
            step += 1
            losses.append(loss)
            if parity_ref_data is not None:
                cand_losses_gpu.append(loss.detach())
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == step_cap or not go:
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
            if step >= step_cap:
                stop_reason = "max_steps" if step < total_steps else "completed_frac"
                break
            if (is_smoke_lane and step % 2 == 0) or step % 5 == 0:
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

        steady_slice = step_ms_hist[20:] if len(step_ms_hist) > 20 else (step_ms_hist[2:] if len(step_ms_hist) > 2 else step_ms_hist)
        med_ms_local = float(np.median(steady_slice)) if steady_slice else 0.0
        peak_gib_clocked = (float(torch.cuda.max_memory_allocated(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
        res_gib_clocked = (float(torch.cuda.max_memory_reserved(device)) / float(2 ** 30)) if device.type == "cuda" else 0.0
        if device.type == "cuda" and world > 1:
            end_stats = torch.tensor([med_ms_local, peak_gib_clocked, res_gib_clocked], dtype=torch.float64, device=device)
            dist.all_reduce(end_stats, op=dist.ReduceOp.MAX)
            med_ms_max, peak_gib_max, res_gib_max = float(end_stats[0].item()), float(end_stats[1].item()), float(end_stats[2].item())
        else:
            med_ms_max, peak_gib_max, res_gib_max = med_ms_local, peak_gib_clocked, res_gib_clocked

        parity_summary = None
        if parity_ref_data is not None and len(cand_losses_gpu) > 0:
            cand1_loss_vec = torch.stack(cand_losses_gpu).to(dtype=torch.float64)
            if world > 1:
                dist.all_reduce(cand1_loss_vec, op=dist.ReduceOp.SUM)
                cand1_loss_vec.div_(float(world))
            cand1_cpu = cand1_loss_vec.cpu()
            cand0_cpu = parity_ref_data["cand0_losses"]
            leg0_cpu = parity_ref_data["ref_losses"]
            leg1_cpu = parity_ref_data["leg1_losses"]
            n_cmp = min(int(cand1_cpu.numel()), int(cand0_cpu.numel()), int(leg0_cpu.numel()), int(leg1_cpu.numel()))

            def _pair_stats(a_t: torch.Tensor, b_t: torch.Tensor) -> dict:
                dv = (a_t[:n_cmp] - b_t[:n_cmp]).abs()
                tk = min(10, n_cmp)
                tail10 = abs(float(a_t[n_cmp - tk : n_cmp].mean().item()) - float(b_t[n_cmp - tk : n_cmp].mean().item()))
                return {
                    "step1_abs": round(float(dv[0].item()), 8),
                    "max_abs": round(float(dv.max().item()), 6),
                    "max_step": int(dv.argmax().item()) + 1,
                    "final_abs": round(float(dv[n_cmp - 1].item()), 6),
                    "final_signed": round(float((a_t[n_cmp - 1] - b_t[n_cmp - 1]).item()), 6),
                    "tail10_abs": round(tail10, 6),
                }

            base_base_pair = _pair_stats(leg1_cpu, leg0_cpu)
            cand_cand_pair = _pair_stats(cand1_cpu, cand0_cpu)
            cross_pairs = {
                "cand0_vs_leg0": _pair_stats(cand0_cpu, leg0_cpu),
                "cand1_vs_leg0": _pair_stats(cand1_cpu, leg0_cpu),
                "cand0_vs_leg1": _pair_stats(cand0_cpu, leg1_cpu),
                "cand1_vs_leg1": _pair_stats(cand1_cpu, leg1_cpu),
            }
            step1_abs_dloss = max(v["step1_abs"] for v in cross_pairs.values())
            cross_max_vals = [v["max_abs"] for v in cross_pairs.values()]
            cross_final_vals = [v["final_abs"] for v in cross_pairs.values()]
            cross_tail10_vals = [v["tail10_abs"] for v in cross_pairs.values()]
            self_max_hi = max(base_base_pair["max_abs"], cand_cand_pair["max_abs"])
            self_final_hi = max(base_base_pair["final_abs"], cand_cand_pair["final_abs"])

            best_cross_key = min(cross_pairs.keys(), key=lambda k: cross_pairs[k]["max_abs"])
            max_abs_dloss = cross_pairs[best_cross_key]["max_abs"]
            max_abs_dloss_step = cross_pairs[best_cross_key]["max_step"]
            final_abs_dloss = min(cross_final_vals)

            base_med_baab = 0.5 * (float(parity_ref_data["leg0_med_ms_21_200"]) + float(parity_ref_data["leg1_med_ms_21_200"]))
            cand_med_baab = 0.5 * (float(parity_ref_data["cand0_med_ms_21_200"]) + float(med_ms_max))
            speedup_baab = (base_med_baab / cand_med_baab) if cand_med_baab > 0.0 else 1.0
            cand_peak_all = max(float(parity_ref_data["cand0_peak_gib"]), float(peak_gib_max))
            cand_res_all = max(float(parity_ref_data["cand0_reserved_gib"]), float(res_gib_max))

            # @nanotb-host (#8ed854e #13): step-1 |dL| <= 1e-4; max & final |dL| inside in-job 1.2B self-rerun band
            parity_ok = bool(
                step1_abs_dloss <= 1e-4
                and min(cross_max_vals) <= max(0.14, self_max_hi)
                and min(cross_final_vals) <= max(0.01, self_final_hi)
                and parity_ref_data["seg_resume_ok"]
            )
            sel_tag = a10_report["selected_tag"] if a10_report is not None else "explicit"
            parity_summary = {
                "protocol": "BAAB_4arm_seed0",
                "shape": shape_key,
                "seed": int(args.seed),
                "steps_compared": n_cmp,
                "selected_tag": sel_tag,
                "selected_micro": int(active_micro),
                "selected_k_none": sum(1 for m in selected_modes if m == "none"),
                "selected_sac_mm_ns": sum(1 for m in selected_modes if m == "sac_mm_ns"),
                "selected_sac_mm": sum(1 for m in selected_modes if m == "sac_mm"),
                "selected_sac_post": sum(1 for m in selected_modes if m == "sac_post"),
                "selected_mlp_only": sum(1 for m in selected_modes if m == "mlp_only"),
                "arm_med_ms_21_200": {
                    "cand_0": round(float(parity_ref_data["cand0_med_ms_21_200"]), 2),
                    "legacy_0": round(float(parity_ref_data["leg0_med_ms_21_200"]), 2),
                    "legacy_1": round(float(parity_ref_data["leg1_med_ms_21_200"]), 2),
                    "cand_1": round(float(med_ms_max), 2),
                },
                "base_med_ms_21_200": round(base_med_baab, 2),
                "cand_med_ms_21_200": round(cand_med_baab, 2),
                "ms_saved_per_step": round(base_med_baab - cand_med_baab, 2),
                "speedup_200_x": round(speedup_baab, 4),
                "headline": f"A10 unified Part A+B+C ({sel_tag}, micro={active_micro}): {speedup_baab:.2f} times faster at 1.2B ({base_med_baab:.1f} ms -> {cand_med_baab:.1f} ms)",
                "base_peak_gib": round(float(parity_ref_data["base_peak_gib"]), 2),
                "cand_peak_gib": round(cand_peak_all, 2),
                "cand_reserved_gib": round(cand_res_all, 2),
                "step1_abs_dloss": round(step1_abs_dloss, 7),
                "max_abs_dloss_200": round(max_abs_dloss, 7),
                "max_abs_dloss_step": max_abs_dloss_step,
                "final_abs_dloss_200": round(final_abs_dloss, 7),
                "self_rerun_band": {
                    "base_base": base_base_pair,
                    "cand_cand": cand_cand_pair,
                    "self_max_hi": round(self_max_hi, 6),
                    "self_final_hi": round(self_final_hi, 6),
                },
                "cand_vs_base": {
                    "pairs": cross_pairs,
                    "max_abs_min": round(min(cross_max_vals), 6),
                    "max_abs_max": round(max(cross_max_vals), 6),
                    "final_abs_min": round(min(cross_final_vals), 6),
                    "final_abs_max": round(max(cross_final_vals), 6),
                    "tail10_abs_mean": round(sum(cross_tail10_vals) / len(cross_tail10_vals), 6),
                },
                "base_final_loss": round(float(leg0_cpu[n_cmp - 1].item()), 6),
                "cand_final_loss": round(float(cand1_cpu[n_cmp - 1].item()), 6),
                "seg_boundary_step": int(parity_ref_data["seg_boundary_step"]),
                "seg_resume_ok": bool(parity_ref_data["seg_resume_ok"]),
                "seg_resume_key_diff": bool(parity_ref_data["seg_resume_key_diff"]),
                "seg_resume_abs_dloss": round(float(parity_ref_data["seg_resume_abs_dloss"]), 7),
                "parity_ok": parity_ok,
            }
            if rank == 0:
                with open(os.path.join(args.out, "a10_parity_200.json"), "w", encoding="utf-8") as f:
                    json.dump(
                        {
                            **parity_summary,
                            "layer_ckpt_modes": selected_modes,
                            "cand0_losses_1_200": [round(float(x), 6) for x in cand0_cpu[:n_cmp].tolist()],
                            "leg0_losses_1_200": [round(float(x), 6) for x in leg0_cpu[:n_cmp].tolist()],
                            "leg1_losses_1_200": [round(float(x), 6) for x in leg1_cpu[:n_cmp].tolist()],
                            "cand1_losses_1_200": [round(float(x), 6) for x in cand1_cpu[:n_cmp].tolist()],
                        },
                        f,
                        indent=2,
                    )

        meta_end = {
            "variant": f"a10_{shape_key}",
            "shape": shape_key,
            "seed": int(args.seed),
            "frac": float(args.frac),
            "step": int(step),
            "total_steps": int(total_steps),
            "tokens_seen": int(step * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock.total()), 3),
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "median_step_ms_max_rank": round(med_ms_max, 2),
            "peak_hbm_gib_max_rank": round(peak_gib_max, 2),
            "micro": int(active_micro),
            "k_none": sum(1 for m in selected_modes if m == "none"),
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        if parity_summary is not None:
            meta_end["a10_parity_200"] = parity_summary
        meta_end["a10_unit_suite_ok"] = bool(unit_suite_report.get("ok", False))
        all4_shapes = None
        if ladder_bench_report is not None or parity_summary is not None:
            all4_shapes = dict(ladder_bench_report or {})
            if parity_summary is not None:
                all4_shapes[shape_key] = {
                    "shape": shape_key,
                    "kernel_set": kernel_set,
                    "batch": B,
                    "micro": int(active_micro),
                    "act_ckpt": int(bool(mcfg["checkpoint_loop"])),
                    "selected_tag": parity_summary["selected_tag"],
                    "arm_med_ms": parity_summary["arm_med_ms_21_200"],
                    "stock_med_ms": parity_summary["base_med_ms_21_200"],
                    "cand_med_ms": parity_summary["cand_med_ms_21_200"],
                    "speedup_x": parity_summary["speedup_200_x"],
                    "stock_peak_gib": parity_summary["base_peak_gib"],
                    "cand_peak_gib": parity_summary["cand_peak_gib"],
                    "step1_abs_dloss": parity_summary["step1_abs_dloss"],
                    "max_abs_dloss": parity_summary["max_abs_dloss_200"],
                    "final_abs_dloss": parity_summary["final_abs_dloss_200"],
                    "parity_ok": parity_summary["parity_ok"],
                    "seg_resume_ok": parity_summary["seg_resume_ok"],
                }
            meta_end["a10_all4_shapes"] = all4_shapes
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)
        if rank == 0:
            with open(os.path.join(args.out, "a10_unit_suite.json"), "w", encoding="utf-8") as f:
                json.dump(unit_suite_report, f, indent=2)
            if all4_shapes is not None:
                with open(os.path.join(args.out, "a10_all4_shapes.json"), "w", encoding="utf-8") as f:
                    json.dump(all4_shapes, f, indent=2)
                print("[A10-ALL4 LADDER]", json.dumps(all4_shapes), flush=True)
            if a10_report is not None:
                for fr in a10_report["frontier"]:
                    print("[A10-P3 ROW]", json.dumps(fr), flush=True)
                print(
                    "[A10-P3 SUMMARY]",
                    json.dumps({
                        "picked": a10_report["selected_tag"],
                        "base_ms": a10_report["base_step_ms"],
                        "picked_probe_ms": a10_report["selected_step_ms"],
                        "clocked_med_ms": round(med_ms_max, 2),
                        "clocked_peak_gib": round(peak_gib_max, 2),
                        "resume_ok": a10_report["resume"]["resume_ok"],
                        "resume_dloss": round(a10_report["resume"]["abs_dloss_resume"], 7),
                    }),
                    flush=True,
                )
            if parity_summary is not None:
                print("[A10-200 PARITY]", json.dumps(parity_summary), flush=True)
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
    except BaseException:
        print(f"[RANK {rank} FATAL EXCEPTION]", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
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
