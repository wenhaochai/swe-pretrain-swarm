"""Main Line v2 production submission (`v1_130m` frozen recipe + Area A2/A4/A6/A10 SM90 kernels, `v6.4`).

    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 [--frac 0.1]

Default CLI (`train.py --data /data --out /out --seed 0`) runs the exact frozen `v1_130m` recipe (`FRAC = 0.1`)
with Area A6 MLP kernels active (`kernel_set="gd_a6"`). Passing `1.2B` ladder dimensions (`--ladder_shape 1_2b` or
`--layers 18 --hidden 2048 --inter 5696 --heads 16 --kv_heads 4 --head_dim 128 --batch 32 --micro 1 --act_ckpt 1`)
runs `gd_a2 + sac_full + A4 + A6` (`kernel_set="gd_a2_a4_a6"`, `ckpt_mode="sac_full"`).
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import traceback

_orig_tmpdir = os.environ.get("TMPDIR", "")
if _orig_tmpdir and os.path.isdir(_orig_tmpdir) and not _orig_tmpdir.startswith(("/tmp", "/dev/shm")):
    os.environ.setdefault("NANOTB_DATA_TMPDIR", _orig_tmpdir)
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_{os.getpid()}_r{_local_rank_env}"
_jit_tmp = f"{_jit_root}/tmp"
for _jit_sub in ("tmp", "triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
atexit.register(shutil.rmtree, _jit_root, True)
os.environ["TMPDIR"] = _jit_tmp
os.environ["TEMP"] = _jit_tmp
os.environ["TMP"] = _jit_tmp
tempfile.tempdir = _jit_tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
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

try:
    import sr35_static_sconv_kv
except ImportError:
    sr35_static_sconv_kv = None

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

LADDER_PRESETS = {
    "130m": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0),
    "1.2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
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
    ap.add_argument("--ladder_shape", default="none", choices=["none", "130m", "300m", "520m", "1.2b", "1_2b"])
    ap.add_argument("--ckpt_mode", default="auto")
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", *M.KERNEL_SETS],
        help="Kernel set switch ('auto' -> 'gd_a2_a4_a6' on 1.2B, 'gd_a6' on 130M/300M/520M; 'v2_base' selects legacy set).",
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


def _select_sac_bwd_act_mode(device: torch.device, N: int, D: int, I: int, rank: int, world: int) -> None:
    a6 = getattr(M, "_A6_MLP", None)
    b40 = getattr(M, "sr40_mlp_bwd_gl", None)
    if device.type != "cuda" or a6 is None or b40 is None:
        return
    obj = [True, "", None]
    if rank == 0:
        try:
            g = torch.Generator(device=device).manual_seed(20261205)
            dout = (torch.randn((N, D), generator=g, device=device, dtype=torch.bfloat16) * 0.25).contiguous()
            wd = (torch.randn((D, I), generator=g, device=device, dtype=torch.bfloat16) * (I ** -0.5)).contiguous()
            gu = (torch.randn((N, 2 * I), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
            for _ in range(4):
                b40.fused_dact_swiglu_bwd_and_act(dout, wd, gu, 4.0, 25.0)
                b40.fused_mlp_down_bwd(dout, wd, gu, 4.0, 25.0)
                a6.softcap_swiglu_fwd(gu, 4.0, 25.0)
            torch.cuda.synchronize(device)
            t_1p: list[float] = []
            t_2p: list[float] = []
            for rep in range(12):
                e0 = torch.cuda.Event(enable_timing=True)
                e1 = torch.cuda.Event(enable_timing=True)
                e2 = torch.cuda.Event(enable_timing=True)
                e3 = torch.cuda.Event(enable_timing=True)
                if rep % 2 == 0:
                    e0.record()
                    b40.fused_dact_swiglu_bwd_and_act(dout, wd, gu, 4.0, 25.0)
                    e1.record()
                    e1.synchronize()
                    t_1p.append(e0.elapsed_time(e1))
                    e2.record()
                    b40.fused_mlp_down_bwd(dout, wd, gu, 4.0, 25.0)
                    a6.softcap_swiglu_fwd(gu, 4.0, 25.0)
                    e3.record()
                    e3.synchronize()
                    t_2p.append(e2.elapsed_time(e3))
                else:
                    e2.record()
                    b40.fused_mlp_down_bwd(dout, wd, gu, 4.0, 25.0)
                    a6.softcap_swiglu_fwd(gu, 4.0, 25.0)
                    e3.record()
                    e3.synchronize()
                    t_2p.append(e2.elapsed_time(e3))
                    e0.record()
                    b40.fused_dact_swiglu_bwd_and_act(dout, wd, gu, 4.0, 25.0)
                    e1.record()
                    e1.synchronize()
                    t_1p.append(e0.elapsed_time(e1))
            ms_1p = statistics.median(t_1p)
            ms_2p = statistics.median(t_2p)
            use_1p = bool(ms_1p <= ms_2p)
            ln = "[a6_sac_bwd_act] " + json.dumps(
                {
                    "N": N,
                    "D": D,
                    "I": I,
                    "one_pass_ms": round(ms_1p, 4),
                    "two_pass_ms": round(ms_2p, 4),
                    "chosen": "one_pass_bwd_and_act" if use_1p else "two_pass_bwd_plus_act_fwd",
                }
            )
            del dout, wd, gu
            obj = [use_1p, ln, None]
        except BaseException as exc:  # noqa: BLE001
            traceback.print_exc()
            obj = [True, "", f"_select_sac_bwd_act_mode failed: {type(exc).__name__}: {exc}"]
    if world > 1:
        dist.broadcast_object_list(obj, src=0)
    if obj[2] is not None:
        raise RuntimeError(obj[2])
    M.A6_USE_1PASS_BWD_ACT = bool(obj[0])
    if hasattr(a6, "register_bwd_and_act_backend"):
        a6.register_bwd_and_act_backend(b40.fused_dact_swiglu_bwd_and_act if M.A6_USE_1PASS_BWD_ACT else None)
    if rank == 0 and obj[1]:
        print(obj[1], flush=True)


def run_startup_kernel_selectors(args, kernel_set: str, N_micro: int, device: torch.device, rank: int, world: int) -> dict:
    sconv_bwd_choice = {}
    if device.type != "cuda":
        return sconv_bwd_choice
    hid_c = int(args.hidden)
    kv_c = int(args.kv_heads) * int(args.head_dim)
    if kernel_set != "v2_base" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({hid_c, kv_c})
        obj = [{}, [], None]
        if rank == 0:
            try:
                ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                obj = [ch, ln, None]
            except BaseException as exc:  # noqa: BLE001
                traceback.print_exc()
                obj = [{}, [], f"select_bwd_impl failed: {type(exc).__name__}: {exc}"]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        if obj[2] is not None:
            raise RuntimeError(obj[2])
        sconv_bwd_choice = obj[0]
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
        if rank == 0:
            for line in obj[1]:
                print(line, flush=True)
    else:
        inkling_static_sconv.BWD_IMPL.clear()

    if kernel_set not in M.PRE_A4_KERNEL_SETS:
        g2_lv = 0
        if hasattr(inkling_static_sconv, "select_res_bwd_impl"):
            o2 = [{}, []]
            if rank == 0:
                try:
                    c2, l2 = inkling_static_sconv.select_res_bwd_impl(device, [hid_c], N=N_micro, iters=20)
                    o2 = [c2, l2]
                except Exception:
                    traceback.print_exc()
            if world > 1:
                dist.broadcast_object_list(o2, src=0)
            inkling_static_sconv.RES_BWD_IMPL.clear()
            inkling_static_sconv.RES_BWD_IMPL.update(o2[0])
            if rank == 0:
                for ln in o2[1]:
                    print(ln, flush=True)
            if o2[0]:
                g2_lv = 1
        if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
            o3 = [{}, []]
            if rank == 0:
                try:
                    c3, l3 = inkling_static_sconv.select_res3_bwd_impl(device, [hid_c], N=N_micro, iters=20)
                    o3 = [c3, l3]
                except Exception:
                    traceback.print_exc()
            if world > 1:
                dist.broadcast_object_list(o3, src=0)
            inkling_static_sconv.RES3_BWD_IMPL.clear()
            inkling_static_sconv.RES3_BWD_IMPL.update(o3[0])
            if rank == 0:
                for ln in o3[1]:
                    print(ln, flush=True)
            if o3[0]:
                g2_lv = 2
        if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
            o4 = [[], []]
            if rank == 0:
                try:
                    ok4, l4 = inkling_static_sconv.check_res4_bwd(device, [hid_c], N=N_micro)
                    o4 = [list(ok4 or []), list(l4 or [])]
                except Exception:
                    traceback.print_exc()
            if world > 1:
                dist.broadcast_object_list(o4, src=0)
            if rank == 0:
                for ln in o4[1]:
                    print(ln, flush=True)
            if hid_c in (o4[0] or []):
                g2_lv = 3
        if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
            o5 = [[], []]
            if rank == 0:
                try:
                    ok5, l5 = inkling_static_sconv.check_scale3(device, [hid_c], N=N_micro)
                    o5 = [list(ok5 or []), list(l5 or [])]
                except Exception:
                    traceback.print_exc()
            if world > 1:
                dist.broadcast_object_list(o5, src=0)
            if rank == 0:
                for ln in o5[1]:
                    print(ln, flush=True)
            if hid_c in (o5[0] or []):
                g2_lv = 4
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = min(g2_lv, 3)
        M.G2_BOUNDARY = (g2_lv >= 4)
        if sr35_static_sconv_kv is not None and hasattr(sr35_static_sconv_kv, "select_kv_impl"):
            kv_o = [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL, ""]
            if rank == 0:
                try:
                    fk, bk, kt = sr35_static_sconv_kv.select_kv_impl(int(N_micro), kv_c, device=device, warmup=6, iters=25)
                    f_us = kt.get("fwd", {}).get(fk, float("nan")) if isinstance(kt, dict) else float("nan")
                    b_us = kt.get("bwd", {}).get(bk, float("nan")) if isinstance(kt, dict) else float("nan")
                    kv_o = [fk, bk, f"[sconv_kv] N={N_micro} C_kv={kv_c} fwd={fk}({f_us:.1f}us) bwd={bk}({b_us:.1f}us)"]
                except Exception:
                    traceback.print_exc()
            if world > 1:
                dist.broadcast_object_list(kv_o, src=0)
            sr35_static_sconv_kv.FWD_KV_IMPL = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_IMPL = kv_o[1]
            sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = kv_o[0]
            sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = kv_o[1]
            if rank == 0 and kv_o[2]:
                print(kv_o[2], flush=True)
            M.set_kv_sconv_mode(True)
        inkling_sconv.set_mode(1)
        if hasattr(inkling_sconv, "select_impl"):
            cur_dyn_shape = (int(N_micro), int(args.kv_heads), int(args.head_dim), hid_c)
            d_obj = [{}, {}, []]
            if rank == 0:
                try:
                    f_ch, b_ch, d_ln = inkling_sconv.select_impl(device, [cur_dyn_shape], N=N_micro, iters=25)
                    d_obj = [f_ch, b_ch, d_ln]
                except Exception:
                    traceback.print_exc()
            if world > 1:
                dist.broadcast_object_list(d_obj, src=0)
            inkling_sconv.FWD_IMPL.clear()
            inkling_sconv.FWD_IMPL.update(d_obj[0])
            inkling_sconv.BWD_IMPL.clear()
            inkling_sconv.BWD_IMPL.update(d_obj[1])
            if rank == 0:
                for line in d_obj[2]:
                    print(line, flush=True)
        M.pin_deterministic_sconv_bwd()
    else:
        M.set_a4_enabled(False)
        M.G2_BWD2 = 0

    if kernel_set not in M.PRE_A6_KERNEL_SETS:
        if getattr(M, "sr39_mlp_fwd_gl", None) is not None and hasattr(M.sr39_mlp_fwd_gl, "select_fwd_impl"):
            fwd39_obj = [{}, [], None]
            save_modes = (True, False) if bool(args.act_ckpt) else (True,)
            if rank == 0:
                try:
                    ch39, ln39 = M.sr39_mlp_fwd_gl.select_fwd_impl(
                        device,
                        [(N_micro, hid_c, int(args.inter))],
                        save_gu_modes=save_modes,
                        has_packed_modes=(True, False),
                        reps=16,
                    )
                    fwd39_obj = [ch39, ln39, None]
                except BaseException as exc:  # noqa: BLE001
                    traceback.print_exc()
                    fwd39_obj = [{}, [], f"sr39 select_fwd_impl failed: {type(exc).__name__}: {exc}"]
            if world > 1:
                dist.broadcast_object_list(fwd39_obj, src=0)
            if fwd39_obj[2] is not None:
                raise RuntimeError(fwd39_obj[2])
            M.sr39_mlp_fwd_gl.FWD_IMPL.update(fwd39_obj[0])
            if rank == 0:
                for line in fwd39_obj[1]:
                    print(line, flush=True)
        if getattr(M, "sr40_mlp_bwd_gl", None) is not None:
            bwd40_obj = [{}, [], None]
            if rank == 0:
                try:
                    ch40, ln40 = M.sr40_mlp_bwd_gl.select_bwd_impl(
                        device,
                        [(N_micro, hid_c, int(args.inter))],
                        packed_modes=(True,),
                        iters=12,
                    )
                    bwd40_obj = [ch40, ln40, None]
                except BaseException as exc:  # noqa: BLE001
                    traceback.print_exc()
                    bwd40_obj = [{}, [], f"sr40 select_bwd_impl failed: {type(exc).__name__}: {exc}"]
            if world > 1:
                dist.broadcast_object_list(bwd40_obj, src=0)
            if bwd40_obj[2] is not None:
                raise RuntimeError(bwd40_obj[2])
            M.sr40_mlp_bwd_gl.BWD_IMPL.update(bwd40_obj[0])
            if rank == 0:
                for line in bwd40_obj[1]:
                    print(line, flush=True)
        if bool(args.act_ckpt):
            _select_sac_bwd_act_mode(device, N_micro, hid_c, int(args.inter), rank, world)
        M.set_a6_mode(3)
    else:
        if getattr(M, "sr40_mlp_bwd_gl", None) is not None:
            M.sr40_mlp_bwd_gl.BWD_IMPL.clear()
        M.set_a6_mode(0)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    return sconv_bwd_choice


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

    if args.ladder_shape != "none":
        for k_p, v_p in LADDER_PRESETS[args.ladder_shape].items():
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

        ks_req = ("gd_a2_a4_a6" if size_tag == "1_2b" else "gd_a6") if args.kernel_set == "auto" else args.kernel_set
        kernel_set = M.configure_kernel_set(ks_req, size=size_tag)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        ckpt_mode_eff = ("sac_full" if size_tag == "1_2b" else "auto") if args.ckpt_mode == "auto" else str(args.ckpt_mode)
        if bool(args.act_ckpt):
            sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile and device.type == "cuda"))
            inkling_ckpt.MODE = ckpt_mode_eff
            inkling_ckpt._PLAN_CACHE.clear()
            sr43_sac_ckpt._SAC_PLAN_CACHE.clear()

        sconv_bwd_choice = run_startup_kernel_selectors(args, kernel_set, N_micro, device, rank, world)
        if args.compile and device.type == "cuda":
            from torch import _dynamo as _torch_dynamo
            if hasattr(_torch_dynamo.config, "cache_size_limit"):
                _torch_dynamo.config.cache_size_limit = max(64, int(_torch_dynamo.config.cache_size_limit))
            if hasattr(_torch_dynamo.config, "accumulated_cache_size_limit"):
                _torch_dynamo.config.accumulated_cache_size_limit = max(
                    256, int(_torch_dynamo.config.accumulated_cache_size_limit)
                )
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

        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            w_ids, w_cats = warm_loader.next(device)
            warm_loader.stop()
            run_step(w_ids, w_cats, step_1idx=1, zero_lr=True)
            torch.cuda.synchronize(device)
            model.init_weights(args.seed)
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            model.mark_weights_dirty()
            mtp_mod.init_weights(args.seed)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        compile_s = round(time.perf_counter() - t_comp0, 2)

        torch.manual_seed(133700 + args.seed * 100 + rank)
        np.random.seed(133700 + args.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)

        clock.init(args.out)
        raw_budget_s = float(clock.budget_seconds())
        is_smoke_lane = (os.environ.get("NANOTB_SMOKE") == "1") or (raw_budget_s <= 180.0)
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
                "variant": f"v2_{size_tag}_a6_v6_4",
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
                "ckpt_mode": str(getattr(inkling_ckpt, "MODE", "none")) if bool(args.act_ckpt) else "none",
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
                    resv_gb = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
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
                        "resv_gb": round(resv_gb, 2),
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
            "variant": f"v2_{size_tag}_a6_v6_4",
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
