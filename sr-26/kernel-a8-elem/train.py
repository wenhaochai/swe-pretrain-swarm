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
import json
import multiprocessing as _mp
import os
import shutil
import tempfile

_is_root_proc = _mp.parent_process() is None
_orig_judge_tmp = os.environ.get("TMPDIR") or ""
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_run_tag_env = os.environ.get("NANOTB_RUN_TAG", f"local_{os.getppid()}")
_shared_tmp = f"/tmp/nanotb_tmp_{os.getuid()}_{_run_tag_env}"
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_p{os.getpid()}_r{_local_rank_env}"
os.makedirs(_shared_tmp, mode=0o755, exist_ok=True)
if _is_root_proc:
    for _jit_sub in ("triton", "inductor", "torch_ext"):
        os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
    # Unconditionally override judge noexec FUSE TMPDIR/TORCHINDUCTOR_CACHE_DIR onto /tmp (exec-enabled GPFS)
    # before importing torch/triton so PyTorch 2.10 Inductor header_CxxBuild never hits EPERM on 1.2B.
    os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
    os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
    atexit.register(shutil.rmtree, _jit_root, True)
os.environ["TMPDIR"] = _shared_tmp
os.environ["TEMP"] = _shared_tmp
os.environ["TMP"] = _shared_tmp
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = _shared_tmp

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))
_budget_smoke = False
try:
    _bpath = os.path.join(os.path.dirname(os.path.abspath(__file__)), "budget.json")
    if os.path.isfile(_bpath):
        with open(_bpath, encoding="utf-8") as _bf:
            _budget_smoke = bool(json.load(_bf).get("smoke"))
except Exception:
    _budget_smoke = False
_is_smoke_env = (os.environ.get("NANOTB_SMOKE") == "1") or _budget_smoke
if _is_smoke_env and _mp.parent_process() is None:
    os.environ["NANOTB_SMOKE"] = "1"
MAX_STEPS = int(os.environ.get("NANOTB_MAX_STEPS", "25" if _is_smoke_env else "200"))
A8_AB_STEPS = int(os.environ.get("NANOTB_A8_AB_STEPS", "0" if _is_smoke_env else "200"))
A8_BENCH_LADDER = int(os.environ.get("NANOTB_A8_BENCH_LADDER", "0" if _is_smoke_env else "1"))

import argparse
import datetime
import gc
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

if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
    if hasattr(torch._inductor.config, "cpp_cache_precompile_headers"):
        torch._inductor.config.cpp_cache_precompile_headers = False

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _p in (os.environ.get("NANOTB_ROOT"), "/task", os.path.dirname(os.path.dirname(HERE))):
    if _p and os.path.isdir(os.path.join(_p, "nanotb")) and _p not in sys.path:
        sys.path.append(_p)

from nanotb import clock
try:
    import a8_bwd_overlap as A8O
except ImportError:
    A8O = None
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr26_optim_elem as SR26
try:
    import sr52_muon_ns as SR52
except ImportError:
    SR52 = None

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
    ap.add_argument("--max_steps", type=int, default=MAX_STEPS)
    ap.add_argument("--a8_ab_steps", type=int, default=A8_AB_STEPS)
    ap.add_argument("--a8_bench_ladder", type=int, default=A8_BENCH_LADDER)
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
        except BaseException as exc:
            traceback.print_exc()
            err_obj[0] = repr(exc)
    if world > 1:
        dist.broadcast_object_list(err_obj, src=0)
    if err_obj[0] is not None:
        raise RuntimeError(f"rank 0 save_submission_checkpoint failed: {err_obj[0]}")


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
    opt = None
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
            os.makedirs(_shared_tmp, mode=0o755, exist_ok=True)
            tempfile.tempdir = _shared_tmp
        eos_id = int(ctok.eos_id)
        phi_arr, _, canon_lut, _ = M.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

        kernel_set = M.configure_kernel_set(args.kernel_set, size="130m")
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)

        # Install Unified Area A8 Stack (Part B `sr52_muon_ns` + Part C `sr26_optim_elem` + Part A `a8_bwd_overlap`)
        if SR52 is not None:
            SR52.install_into_optim_zero1(OZ, enabled=True)
        SR26.install_into_optim_zero1(OZ)
        if A8O is not None:
            SR26.install_into_a8_overlap(A8O)

        sconv_bwd_choice = {}
        ns_impl_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [{}, [], None]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln, None]
                    except BaseException as exc:
                        tb_s = traceback.format_exc()
                        traceback.print_exc()
                        obj = [{}, [], f"{exc!r}\n{tb_s}"]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if obj[2] is not None:
                    raise RuntimeError(f"rank 0 select_bwd_impl failed: {obj[2]}")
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

            if SR52 is not None and hasattr(SR52, "select_ns_impl") and hasattr(SR52, "bucket_shapes_for_model"):
                obj_ns = [{}, [], None]
                if rank == 0:
                    try:
                        with torch.device("meta"):
                            _m_meta = M.Inkling2Mini(build_model_config(args, ctok))
                        _ns_shapes = list(SR52.bucket_shapes_for_model(_m_meta, world))
                        del _m_meta
                        if _is_smoke_env or int(args.a8_bench_ladder) > 0:
                            import a8_ladder_bench as _A8LB_SMK
                            for _sk_s, _sp_s in _A8LB_SMK.LADDER_SPECS.items():
                                _ns_s = argparse.Namespace(
                                    layers=_sp_s["layers"], hidden=_sp_s["hidden"], inter=_sp_s["inter"],
                                    heads=_sp_s["heads"], kv_heads=_sp_s["kv_heads"], head_dim=_sp_s["head_dim"],
                                    qk_l2_clip=_sp_s["qk_l2_clip"], seq_len=int(args.seq_len), act_ckpt=_sp_s["act_ckpt"],
                                )
                                with torch.device("meta"):
                                    _m_s = M.Inkling2Mini(build_model_config(_ns_s, ctok))
                                for _tp in SR52.bucket_shapes_for_model(_m_s, world):
                                    if _tp not in _ns_shapes:
                                        _ns_shapes.append(_tp)
                                del _m_s
                        _ns_iters = 5 if _is_smoke_env else 20
                        ch_ns, ln_ns = SR52.select_ns_impl(device, _ns_shapes, iters=_ns_iters)
                        obj_ns = [ch_ns, ln_ns, None]
                    except BaseException as exc:
                        tb_ns = traceback.format_exc()
                        traceback.print_exc()
                        obj_ns = [{}, [], f"{exc!r}\n{tb_ns}"]
                if world > 1:
                    dist.broadcast_object_list(obj_ns, src=0)
                if obj_ns[2] is not None:
                    raise RuntimeError(f"rank 0 select_ns_impl failed: {obj_ns[2]}")
                ns_impl_choice, ns_impl_lines = obj_ns[0], obj_ns[1]
                SR52.NS_IMPL.clear()
                SR52.NS_IMPL.update(ns_impl_choice)
                if rank == 0:
                    for line in ns_impl_lines:
                        print(line, flush=True)
                if hasattr(SR52, "clear_workspaces"):
                    SR52.clear_workspaces()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

        if (
            (_is_smoke_env or int(args.a8_ab_steps) > 0 or int(args.a8_bench_ladder) > 0)
            and device.type == "cuda"
        ):
            if A8O is not None:
                A8O.run_smoke_verification_8gpu(device, args.out)
            else:
                import a8_verify as _A8V_UNIT
                _will_run_4shape_bench = bool(_is_smoke_env or int(args.a8_bench_ladder) > 0)
                _A8V_UNIT.run_gpu_preclock_suite(
                    device, rank, world, args.out, full_bench=False, run_bench=(not _will_run_4shape_bench)
                )
            if _is_smoke_env or int(args.a8_bench_ladder) > 0:
                import a8_verify as _A8V_SMK
                _smk_opt_bench = _A8V_SMK.run_gpu_4shape_optim_bench(
                    device=device,
                    rank=rank,
                    world=world,
                    n_warmup=(3 if _is_smoke_env else 6),
                    n_rounds=(5 if _is_smoke_env else 8),
                    iters_per_slot=(2 if _is_smoke_env else 3),
                    shapes=("130M", "300M", "520M", "1.2B"),
                )
                if rank == 0:
                    try:
                        print("A8_SMOKE_4SHAPE_OPT_BENCH", json.dumps(_smk_opt_bench), flush=True)
                        os.makedirs(args.out, exist_ok=True)
                        with open(os.path.join(args.out, "a8_4shape_opt_bench.json"), "w", encoding="utf-8") as _fb:
                            json.dump(_smk_opt_bench, _fb, indent=2)
                    except Exception:
                        traceback.print_exc()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            if world > 1:
                dist.barrier()

        if args.compile and device.type == "cuda":
            if hasattr(torch, "_inductor") and hasattr(torch._inductor, "config"):
                if hasattr(torch._inductor.config, "cpp_cache_precompile_headers"):
                    torch._inductor.config.cpp_cache_precompile_headers = False
            torch._dynamo.config.cache_size_limit = max(
                256, int(getattr(torch._dynamo.config, "cache_size_limit", 8))
            )
            if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
                torch._dynamo.config.accumulated_cache_size_limit = max(
                    1024, int(torch._dynamo.config.accumulated_cache_size_limit)
                )
            M.compile_blocks()
            OZ.compile_optim_helpers()

        ladder_results: dict[str, dict] = {}
        if int(args.a8_bench_ladder) > 0 and device.type == "cuda":
            import a8_ladder_bench as A8LB
            ladder_results = A8LB.run_ladder_benchmark(
                stream=stream,
                ctok=ctok,
                canon_lut=canon_lut,
                phi_arr=phi_arr,
                device=device,
                rank=rank,
                world=world,
                seed=int(args.seed),
                lr_mult=float(args.lr_mult),
                seq_len=int(args.seq_len),
                ce_chunk=int(args.ce_chunk),
                mtp_cap=int(args.mtp_cap),
                kernel_set=kernel_set,
                saved_sconv_bwd_choice=sconv_bwd_choice,
                warmup_steps=int(os.environ.get("NANOTB_A8_LADDER_WARMUP_STEPS", "20")),
                measure_steps=int(os.environ.get("NANOTB_A8_LADDER_MEASURE_STEPS", "180")),
                out_dir=args.out,
                build_model_config_fn=build_model_config,
                loader_cls=InklingLoader,
                mtp_adapter_cls=ToolCallMTPAdapter,
                step_wsd_fn=step_wsd_schedule,
                aux_sched_fn=compute_aux_schedules,
            )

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

        def _make_opt():
            return OZ.ShardedInklingMuonH(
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

        opt = _make_opt()
        if device.type == "cuda" and SR52 is not None and hasattr(SR52, "ensure_ns_tuned"):
            SR52.ensure_ns_tuned(
                device,
                [tuple(int(x) for x in v.shape) for v in opt.P_sh.values()],
                rank=rank,
                world=world,
                iters=20,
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
        if getattr(opt, "_a8_overlap", None) is not None:
            opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)

        def _make_mtp_opt(use_sr26: bool = True):
            m_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                fused=(device.type == "cuda" and not use_sr26),
            )
            if use_sr26:
                m_opt._sr26_mtp_engine = SR26.make_mtp_adam_engine(
                    m_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0
                )
            return m_opt

        mtp_opt = _make_mtp_opt(use_sr26=True)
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

        ev_bwd_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
        ev_step_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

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
                mtp_used_last: list[torch.nn.Parameter] = []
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
                        if is_last:
                            mtp_used_last.extend(mtp_mod.head2.parameters())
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
                        if is_last:
                            mtp_used_last.extend(mtp_mod.head3.parameters())

                a8_overlapped = False
                if is_last:
                    mtp_lr_cur = (peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))) if (mtp_active and lr_cur > 0.0) else 0.0
                    gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
                    a8_overlapped = getattr(opt, 'begin_backward_overlap', lambda **kw: False)(
                        lr=lr_cur,
                        adam_lr=adam_lr_cur,
                        gW_full_or_pad=gW_src_for_gloo,
                        head_works_list=head_works,
                        mom_cd_frac=mom_cd_cur,
                        batch_mult=batch_mult,
                        fball_radius_scale=1.0,
                        mtp_active=mtp_active,
                        mtp_used_params=mtp_used_last,
                        mtp_opt=mtp_opt,
                        mtp_lr=mtp_lr_cur,
                    )
                tot_m.backward()

            if ev_bwd_end is not None:
                ev_bwd_end.record()

            mtp_work = None
            if mtp_active and not a8_overlapped and world > 1:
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

            if mtp_active and not a8_overlapped:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None)
                    if mtp_eng is not None and mtp_eng.use_triton:
                        pg0 = mtp_opt.param_groups[0]
                        b1_m, b2_m = pg0.get("betas", (0.9, 0.98))
                        mtp_eng.step_and_clip(
                            lr_0=mtp_lr, wd_0=float(pg0.get("weight_decay", 0.01)),
                            lr_1=mtp_lr, wd_1=float(pg0.get("weight_decay", 0.01)),
                            b1=float(b1_m), b2=float(b2_m), eps=float(pg0.get("eps", 1e-8)),
                            adam_opt=mtp_opt,
                        )
                    else:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        for grp in mtp_opt.param_groups:
                            grp["lr"] = mtp_lr
                        mtp_opt.step()

            if ev_step_end is not None:
                ev_step_end.record()

            args_nll = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
            return loss_step, args_nll, lr_cur / max(1e-12, peak_lr), st

        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights before `clock.init()`
        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
        compile_s = round(time.perf_counter() - t_comp0, 2)

        ab_steps = min(total_steps, max(0, int(args.a8_ab_steps)))
        ref_ab_ms_max = None
        ref_ab_opt_ms_max = None
        ref_ab_peak_gb = None
        ref_ab_loss_mean = None
        ref_ab_loss_r0 = None
        ref2_ab_ms_max = None
        ref2_ab_opt_ms_max = None
        ref2_ab_loss_mean = None
        cand0_ab_ms_max = None
        cand0_ab_opt_ms_max = None
        cand0_ab_loss_mean = None
        if ab_steps > 0 and device.type == "cuda":
            init_sd_ab = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_ab = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

            def _run_pre_arm(disable_all_a8: bool):
                nonlocal opt, mtp_opt
                if opt is not None and getattr(opt, "_a8_overlap", None) is not None:
                    opt._a8_overlap.destroy_comm_groups()
                del opt
                gc.collect()
                torch.cuda.empty_cache()

                if SR52 is not None:
                    SR52.set_sr52_enabled(OZ, not disable_all_a8)
                    if disable_all_a8 and hasattr(SR52, "clear_workspaces"):
                        SR52.clear_workspaces()
                torch.cuda.empty_cache()
                model.load_state_dict({k: v.to(device) for k, v in init_sd_ab.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_ab.items()})
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv

                prev_dis = os.environ.get("NANOTB_DISABLE_A8_OVERLAP")
                prev_sr26 = os.environ.get("NANOTB_DISABLE_SR26")
                if disable_all_a8:
                    os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "1"
                    os.environ["NANOTB_DISABLE_SR26"] = "1"
                try:
                    opt = _make_opt()
                finally:
                    if prev_dis is None:
                        os.environ.pop("NANOTB_DISABLE_A8_OVERLAP", None)
                    else:
                        os.environ["NANOTB_DISABLE_A8_OVERLAP"] = prev_dis
                    if prev_sr26 is None:
                        os.environ.pop("NANOTB_DISABLE_SR26", None)
                    else:
                        os.environ["NANOTB_DISABLE_SR26"] = prev_sr26
                mtp_opt = _make_mtp_opt(use_sr26=(not disable_all_a8))
                if getattr(opt, "_a8_overlap", None) is not None:
                    opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)

                if args.compile:
                    opt.warmup_compiled_helpers()
                    w_ld = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                    wb_ids, wb_cats = w_ld.next(device)
                    w_ld.stop()
                    run_step(wb_ids, wb_cats, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    del wb_ids, wb_cats
                    model.load_state_dict({k: v.to(device) for k, v in init_sd_ab.items()})
                    mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_ab.items()})
                    mtp_opt = _make_mtp_opt(use_sr26=(not disable_all_a8))
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        p.grad = fv
                    opt.reset_from_model()
                    opt.zero_grads()

                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                torch.manual_seed(133700 + args.seed * 100 + rank)
                np.random.seed(133700 + args.seed * 100 + rank)
                torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
                arm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                model.train()
                ms_loc, opt_ms_loc, ls_gpu = [], [], []
                for s_ab in range(ab_steps):
                    r_ids, r_cats = arm_loader.next(device)
                    torch.cuda.synchronize()
                    t_ab0 = time.perf_counter()
                    l_ab, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_ab + 1, zero_lr=False)
                    torch.cuda.synchronize()
                    ms_loc.append((time.perf_counter() - t_ab0) * 1000.0)
                    opt_ms_loc.append(float(ev_bwd_end.elapsed_time(ev_step_end)))
                    ls_gpu.append(l_ab.detach())
                arm_loader.stop()

                pk_loc = float(torch.cuda.max_memory_allocated(device) / (2 ** 30))
                t_ms_a = torch.tensor(ms_loc, dtype=torch.float64, device=device)
                t_opt_a = torch.tensor(opt_ms_loc, dtype=torch.float64, device=device)
                t_pk_a = torch.tensor([pk_loc], dtype=torch.float64, device=device)
                t_ls_r0_a = torch.stack(ls_gpu).to(torch.float64)
                t_ls_mn_a = t_ls_r0_a.clone()
                if world > 1:
                    dist.all_reduce(t_ms_a, op=dist.ReduceOp.MAX)
                    dist.all_reduce(t_opt_a, op=dist.ReduceOp.MAX)
                    dist.all_reduce(t_pk_a, op=dist.ReduceOp.MAX)
                    dist.all_reduce(t_ls_mn_a, op=dist.ReduceOp.AVG)
                return (
                    t_ms_a.cpu().tolist(),
                    t_opt_a.cpu().tolist(),
                    float(t_pk_a.item()),
                    t_ls_mn_a.cpu().tolist(),
                    t_ls_r0_a.cpu().tolist(),
                )

            # True 4-arm ABBA across 200 steps on 130M: cand0 (A), ref0 (B), ref1 (B), then clocked cand1 (A)
            cand0_ab_ms_max, cand0_ab_opt_ms_max, _, cand0_ab_loss_mean, _ = _run_pre_arm(disable_all_a8=False)
            ref_ab_ms_max, ref_ab_opt_ms_max, ref0_pk, ref_ab_loss_mean, ref_ab_loss_r0 = _run_pre_arm(disable_all_a8=True)
            ref2_ab_ms_max, ref2_ab_opt_ms_max, ref1_pk, ref2_ab_loss_mean, _ = _run_pre_arm(disable_all_a8=True)
            ref_ab_peak_gb = max(ref0_pk, ref1_pk)

            if opt is not None and getattr(opt, "_a8_overlap", None) is not None:
                opt._a8_overlap.destroy_comm_groups()
            del opt
            gc.collect()
            torch.cuda.empty_cache()
            if SR52 is not None:
                SR52.set_sr52_enabled(OZ, True)
            model.load_state_dict({k: v.to(device) for k, v in init_sd_ab.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_ab.items()})
            mtp_opt = _make_mtp_opt(use_sr26=True)
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                p.grad = fv
            opt = _make_opt()
            if getattr(opt, "_a8_overlap", None) is not None:
                opt._a8_overlap.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)
            if args.compile:
                opt.warmup_compiled_helpers()
                w_ld2 = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                wb_ids2, wb_cats2 = w_ld2.next(device)
                w_ld2.stop()
                run_step(wb_ids2, wb_cats2, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                del wb_ids2, wb_cats2
                model.load_state_dict({k: v.to(device) for k, v in init_sd_ab.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_ab.items()})
                opt.reset_from_model()
                opt.zero_grads()
                mtp_opt = _make_mtp_opt(use_sr26=True)
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv
            del init_sd_ab, init_mtp_ab
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        torch.manual_seed(133700 + args.seed * 100 + rank)
        np.random.seed(133700 + args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        declared_budget = os.environ.get("NANOTB_BUDGET_DECLARED") == "1"
        is_smoke_lane = _is_smoke_env
        if is_smoke_lane:
            hard_wall_s = 395.0
            wall_stop_s = 370.0
        elif declared_budget:
            hard_wall_s = raw_budget_s
            wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))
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
                    "ns_impl_choice": {str(k): v for k, v in ns_impl_choice.items()},
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)
                logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
            except BaseException as exc:
                traceback.print_exc()
                plan_err[0] = repr(exc)
        if world > 1:
            dist.broadcast_object_list(plan_err, src=0)
        if plan_err[0] is not None:
            raise RuntimeError(f"rank 0 plan/log setup failed: {plan_err[0]}")

        run_limit_steps = min(total_steps, int(args.max_steps)) if int(args.max_steps) > 0 else total_steps
        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        all_step_ms_local: list[float] = []
        all_opt_ms_local: list[float] = []
        all_step_losses_gpu: list[torch.Tensor] = []
        t_log = time.perf_counter()
        n_log = 0

        while step < run_limit_steps:
            ids_bl, cats_bl = loader.next(device)
            prev_clk_tot = float(clock.total())
            clock.start()
            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            go = clock.stop()
            all_step_ms_local.append((float(clock.total()) - prev_clk_tot) * 1000.0)
            if ev_bwd_end is not None and ev_step_end is not None:
                all_opt_ms_local.append(float(ev_bwd_end.elapsed_time(ev_step_end)))
            all_step_losses_gpu.append(loss.detach())
            step += 1
            losses.append(loss)
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == run_limit_steps or not go:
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
            if step >= run_limit_steps:
                stop_reason = "max_steps" if (int(args.max_steps) > 0 and run_limit_steps < total_steps) else "completed_frac"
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

        median_ms_after20_max_rank = None
        opt_exposed_ms_after20_max_rank = None
        cand_peak_gb_max = None
        ab_rep = None
        full_4shape = None
        if all_step_ms_local:
            t_ms_cand = torch.tensor(all_step_ms_local, dtype=torch.float64, device=device)
            t_ls_cand_r0 = torch.stack(all_step_losses_gpu).to(torch.float64)
            t_ls_cand_mean = t_ls_cand_r0.clone()
            cand_peak_loc = (float(torch.cuda.max_memory_allocated(device) / (2 ** 30))) if device.type == "cuda" else 0.0
            t_peak_cand = torch.tensor([cand_peak_loc], dtype=torch.float64, device=device)
            t_opt_cand = (
                torch.tensor(all_opt_ms_local, dtype=torch.float64, device=device)
                if all_opt_ms_local
                else None
            )
            if world > 1:
                dist.all_reduce(t_ms_cand, op=dist.ReduceOp.MAX)
                dist.all_reduce(t_peak_cand, op=dist.ReduceOp.MAX)
                dist.all_reduce(t_ls_cand_mean, op=dist.ReduceOp.AVG)
                if t_opt_cand is not None:
                    dist.all_reduce(t_opt_cand, op=dist.ReduceOp.MAX)
            cand_ms_max = t_ms_cand.cpu().tolist()
            cand_ls_mean = t_ls_cand_mean.cpu().tolist()
            cand_ls_r0 = t_ls_cand_r0.cpu().tolist()
            cand_peak_gb_max = round(float(t_peak_cand.item()), 2)
            tail_ms = cand_ms_max[20:] if len(cand_ms_max) > 20 else cand_ms_max
            median_ms_after20_max_rank = round(float(np.median(tail_ms)), 3)
            if t_opt_cand is not None:
                cand_opt_max = t_opt_cand.cpu().tolist()
                tail_opt = cand_opt_max[20:] if len(cand_opt_max) > 20 else cand_opt_max
                opt_exposed_ms_after20_max_rank = round(float(np.median(tail_opt)), 3)
            else:
                cand_opt_max = None

            if rank == 0:
                try:
                    if ref_ab_ms_max is not None:
                        n_cmp = min(len(ref_ab_ms_max), len(cand_ms_max))

                        def _tail_med(arr):
                            if not arr:
                                return None
                            sl = arr[20:n_cmp] if n_cmp > 20 else arr[:n_cmp]
                            return float(np.median(sl))

                        med_ref0 = _tail_med(ref_ab_ms_max)
                        med_ref1 = _tail_med(ref2_ab_ms_max)
                        med_cand0 = _tail_med(cand0_ab_ms_max)
                        med_cand1 = _tail_med(cand_ms_max)
                        med_ref = 0.5 * (med_ref0 + med_ref1) if (med_ref1 is not None) else med_ref0
                        med_cand = 0.5 * (med_cand0 + med_cand1) if (med_cand0 is not None) else med_cand1

                        med_opt_ref0 = _tail_med(ref_ab_opt_ms_max)
                        med_opt_ref1 = _tail_med(ref2_ab_opt_ms_max)
                        med_opt_cand0 = _tail_med(cand0_ab_opt_ms_max)
                        med_opt_cand1 = _tail_med(cand_opt_max)
                        med_opt_ref = (
                            0.5 * (med_opt_ref0 + med_opt_ref1)
                            if (med_opt_ref0 is not None and med_opt_ref1 is not None)
                            else med_opt_ref0
                        )
                        med_opt_cand = (
                            0.5 * (med_opt_cand0 + med_opt_cand1)
                            if (med_opt_cand0 is not None and med_opt_cand1 is not None)
                            else med_opt_cand1
                        )
                        d_mean = [abs(cand_ls_mean[i] - ref_ab_loss_mean[i]) for i in range(n_cmp)]
                        d_r0 = [abs(cand_ls_r0[i] - ref_ab_loss_r0[i]) for i in range(n_cmp)]
                        d_base_self = (
                            [abs(ref2_ab_loss_mean[i] - ref_ab_loss_mean[i]) for i in range(n_cmp)]
                            if ref2_ab_loss_mean is not None
                            else None
                        )
                        d_cand_self = (
                            [abs(cand_ls_mean[i] - cand0_ab_loss_mean[i]) for i in range(n_cmp)]
                            if cand0_ab_loss_mean is not None
                            else None
                        )
                        ab_rep = {
                            "shape": "130M",
                            "arm_order": "ABBA_4arm",
                            "steps_compared": n_cmp,
                            "ref_median_ms_after20_max_rank": round(med_ref, 3),
                            "cand_median_ms_after20_max_rank": round(med_cand, 3),
                            "speedup_ratio": round(med_ref / max(1e-6, med_cand), 5),
                            "delta_ms_per_step": round(med_cand - med_ref, 3),
                            "cand0_median_ms": round(med_cand0, 3) if med_cand0 is not None else None,
                            "ref0_median_ms": round(med_ref0, 3) if med_ref0 is not None else None,
                            "ref1_median_ms": round(med_ref1, 3) if med_ref1 is not None else None,
                            "cand1_median_ms": round(med_cand1, 3) if med_cand1 is not None else None,
                            "ref_opt_exposed_ms_after20_max_rank": round(med_opt_ref, 3) if med_opt_ref is not None else None,
                            "cand_opt_exposed_ms_after20_max_rank": round(med_opt_cand, 3) if med_opt_cand is not None else None,
                            "opt_exposed_saved_ms": (
                                round(med_opt_ref - med_opt_cand, 3)
                                if (med_opt_ref is not None and med_opt_cand is not None)
                                else None
                            ),
                            "step1_abs_dloss_mean": round(d_mean[0], 8),
                            "max_abs_dloss_mean": round(max(d_mean), 6),
                            "final_abs_dloss_mean": round(d_mean[-1], 6),
                            "rms_dloss_mean": round(float(np.sqrt(np.mean(np.square(d_mean)))), 6),
                            "base_self_max_abs_dloss": round(max(d_base_self), 6) if d_base_self else None,
                            "base_self_final_abs_dloss": round(d_base_self[-1], 6) if d_base_self else None,
                            "cand_self_max_abs_dloss": round(max(d_cand_self), 6) if d_cand_self else None,
                            "cand_self_final_abs_dloss": round(d_cand_self[-1], 6) if d_cand_self else None,
                            "step1_abs_dloss_r0": round(d_r0[0], 8),
                            "max_abs_dloss_r0": round(max(d_r0), 6),
                            "final_abs_dloss_r0": round(d_r0[-1], 6),
                            "ref_peak_mem_gb": round(ref_ab_peak_gb, 2) if ref_ab_peak_gb is not None else None,
                            "cand_peak_mem_gb": cand_peak_gb_max,
                            "delta_peak_mem_gb": (
                                round(cand_peak_gb_max - ref_ab_peak_gb, 2)
                                if (ref_ab_peak_gb is not None and cand_peak_gb_max is not None)
                                else None
                            ),
                        }
                        with open(os.path.join(args.out, "a8_parity_200.json"), "w", encoding="utf-8") as f:
                            json.dump(ab_rep, f, indent=2)
                        print("A8_200STEP_PARITY", json.dumps(ab_rep), flush=True)

                    if ab_rep is not None or ladder_results:
                        full_4shape = {}
                        if ab_rep is not None:
                            full_4shape["130M"] = ab_rep
                        for k_sh, v_sh in ladder_results.items():
                            full_4shape[k_sh] = v_sh
                        with open(os.path.join(args.out, "a8_4shape_summary.json"), "w", encoding="utf-8") as f:
                            json.dump(full_4shape, f, indent=2)
                except BaseException:
                    traceback.print_exc()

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
            "median_ms_after20_max_rank": median_ms_after20_max_rank,
            "opt_exposed_ms_after20_max_rank": opt_exposed_ms_after20_max_rank,
            "peak_mem_gb": cand_peak_gb_max,
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)
        if rank == 0:
            try:
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
                if ab_rep is not None:
                    print("A8_200STEP_PARITY", json.dumps(ab_rep), flush=True)
                if full_4shape is not None:
                    print("A8_4SHAPE_SUMMARY", json.dumps(full_4shape), flush=True)
            except BaseException:
                traceback.print_exc()

        # Clean distributed teardown ONLY on normal completion (never inside finally, per ANNOUNCEMENTS 01:48 UTC)
        if opt is not None and getattr(opt, "_a8_overlap", None) is not None:
            opt._a8_overlap.destroy_comm_groups()
        if SR52 is not None:
            SR52.clear_workspaces()
        if stream is not None:
            if hasattr(stream, "toks"):
                stream.toks.clear()
            if hasattr(stream, "cats"):
                stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0:
            if tmp_store_dir and os.path.isdir(tmp_store_dir):
                shutil.rmtree(tmp_store_dir, ignore_errors=True)
                tmp_store_dir = None
            if _shared_tmp and os.path.isdir(_shared_tmp):
                shutil.rmtree(_shared_tmp, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
    finally:
        if sys.exc_info()[0] is not None:
            print(f"[rank {rank}] UNHANDLED EXCEPTION IN train.py:", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stderr.flush()
            sys.stdout.flush()
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if rank == 0 and not use_ddp:
            if tmp_store_dir and os.path.isdir(tmp_store_dir):
                shutil.rmtree(tmp_store_dir, ignore_errors=True)
            if _shared_tmp and os.path.isdir(_shared_tmp):
                shutil.rmtree(_shared_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
