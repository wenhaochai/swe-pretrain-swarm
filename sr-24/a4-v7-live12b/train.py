"""Area A4 Wave-3 (`v7`) 1.2B validation on exact live `gd_a2 + host sac_full + A4` stack (`#aad67c1 #37/#38`).

    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 [--frac 0.1]

Measures BOTH:
  1. `v7_partB_only` vs `live_v2` (`ea0ce6adb` + `#dbc99fe #25` `scan_r32_u1_w1` pin): isolates ONLY the
     ~35-line zero-atomic 2-launch Part B `hd=128` backward (`w4_mr64` + `_reduce_dsw_kv_kernel`) on top of
     the exact live `1.2B` (`w7880`) stack (`gd_a2` + `sr43_sac_ckpt` `sac_full` + A4 `v2`).
  2. `v7_all` vs `live_v2`: full Wave-3 A4 (`Part A + Part B + Part C`) on the exact live `1.2B` stack.

Reports 40-step 4-arm `ABBA` (`steps 11..40` median max-rank `ms/step`, rerun pairs `AD` & `BC` vs the live
stack's `1.94e-04` FA3 atomic rerun spread, all 4 cross pairs `AB/AC/DB/DC`, peak allocated & reserved GiB/rank)
plus 200-step `Rule 12` parity + clocked `1.2B` checkpoint save.
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile

_EARLY_RANK = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
_SHARED_TMP = f"/tmp/nanotb_tmp_{os.getuid()}"
_JIT_ROOT = f"/tmp/nanotb_a4_{os.getuid()}_p{os.getpid()}_r{_EARLY_RANK}"
os.makedirs(_SHARED_TMP, mode=0o755, exist_ok=True)
for _jit_sub in ("triton", "inductor", "torch_ext"):
    os.makedirs(f"{_JIT_ROOT}/{_jit_sub}", mode=0o755, exist_ok=True)
os.environ["TRITON_CACHE_DIR"] = f"{_JIT_ROOT}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_JIT_ROOT}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_JIT_ROOT}/torch_ext"
os.environ["_NANOTB_A4_JIT_PID"] = str(os.getpid())
os.environ["TMPDIR"] = _SHARED_TMP
os.environ["TEMP"] = _SHARED_TMP
os.environ["TMP"] = _SHARED_TMP
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = _SHARED_TMP
atexit.register(shutil.rmtree, _JIT_ROOT, True)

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

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

_A4_SUMMARY_LINES: list[str] = []
_A4_SUMMARY_PRINTED = False


def _record_a4_line(line: str) -> None:
    _A4_SUMMARY_LINES.append(line)


def _emit_a4_final_summary(force: bool = False) -> None:
    global _A4_SUMMARY_PRINTED
    if _A4_SUMMARY_PRINTED and not force:
        return
    if not _A4_SUMMARY_LINES:
        return
    _A4_SUMMARY_PRINTED = True
    print("[a4_final_summary_begin]", flush=True)
    for ln in _A4_SUMMARY_LINES:
        print(ln, flush=True)
    print("[a4_final_summary_end]", flush=True)


if _EARLY_RANK == 0:
    atexit.register(_emit_a4_final_summary)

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
import kprof as KP
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr24_dyn_sconv
import sr35_static_sconv_kv
import sr43_sac_ckpt
import sr71_sconv_res


LADDER_CONFIGS = {
    "130m": dict(layers=12, hidden=512,  inter=576,  heads=8,  kv_heads=2, head_dim=64,  qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "300m": dict(layers=12, hidden=768,  inter=2688, heads=12, kv_heads=4, head_dim=64,  qk_l2_clip=16.0, batch=16, micro=2, act_ckpt=0),
    "520m": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64,  qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=0),
    "1_2b": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1),
}
LADDER_DYN_SHAPES = [
    (65536, 2, 64, 512),   # 130M
    (65536, 4, 64, 768),   # 300M
    (32768, 4, 64, 1024),  # 520M
    (32768, 4, 128, 2048), # 1.2B
]


def _select_a4_part_ac_cuda(device, rank: int, world: int, hidden_c: int, kv_c: int, n_micro_tok: int, log_fn=None) -> tuple[int, dict]:
    """Collective-safe startup selection for Area A4 Part A (`sr71_sconv_res`) and Part C (`sr35_static_sconv_kv`)."""
    v7_ac: dict = {
        "res_fwd": {},
        "res_bwd": {},
        "res3_bwd": {},
        "kv_fwd": {},
        "kv_bwd": {},
        "kv_pk": {},
    }
    objf = [{}, [], ""]
    if rank == 0:
        try:
            chf, lnf = sr71_sconv_res.select_res_fwd_impl(device, [int(hidden_c)], N=int(n_micro_tok), iters=20)
            objf = [chf, lnf, ""]
        except BaseException as e:
            traceback.print_exc()
            objf = [{}, [], f"[sconv_res_fwd] select_res_fwd_impl raised {type(e).__name__}: {e}"]
    if world > 1:
        dist.broadcast_object_list(objf, src=0)
    if objf[2]:
        raise RuntimeError(objf[2])
    v7_ac["res_fwd"] = dict(objf[0] or {})
    sr71_sconv_res.RES_FWD_IMPL.clear()
    sr71_sconv_res.RES_FWD_IMPL.update(v7_ac["res_fwd"])
    if rank == 0:
        for ln in objf[1]:
            print(ln, flush=True)
            KP.note(ln)
            if log_fn is not None:
                log_fn(ln)

    obj2 = [{}, [], ""]
    if rank == 0:
        try:
            ch2, ln2 = sr71_sconv_res.select_res_bwd_impl(device, [int(hidden_c)], N=int(n_micro_tok), iters=20)
            obj2 = [ch2, ln2, ""]
        except BaseException as e:
            traceback.print_exc()
            obj2 = [{}, [], f"[sconv_res] select_res_bwd_impl raised {type(e).__name__}: {e}"]
    if world > 1:
        dist.broadcast_object_list(obj2, src=0)
    if obj2[2]:
        raise RuntimeError(obj2[2])
    v7_ac["res_bwd"] = dict(obj2[0] or {})
    sr71_sconv_res.RES_BWD_IMPL.clear()
    sr71_sconv_res.RES_BWD_IMPL.update(v7_ac["res_bwd"])
    if rank == 0:
        for ln in obj2[1]:
            print(ln, flush=True)
            KP.note(ln)
            if log_fn is not None:
                log_fn(ln)

    g2_level = 2 if int(hidden_c) in sr71_sconv_res.RES_BWD_IMPL else 0
    if g2_level >= 2:
        obj3 = [{}, [], ""]
        if rank == 0:
            try:
                ch3, ln3 = sr71_sconv_res.select_res3_bwd_impl(device, [int(hidden_c)], N=int(n_micro_tok), iters=20)
                obj3 = [ch3, ln3, ""]
            except BaseException as e:
                traceback.print_exc()
                obj3 = [{}, [], f"[sconv_res3] select_res3_bwd_impl raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(obj3, src=0)
        if obj3[2]:
            raise RuntimeError(obj3[2])
        v7_ac["res3_bwd"] = dict(obj3[0] or {})
        sr71_sconv_res.RES3_BWD_IMPL.clear()
        sr71_sconv_res.RES3_BWD_IMPL.update(v7_ac["res3_bwd"])
        if rank == 0:
            for ln in obj3[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)
        if int(hidden_c) in sr71_sconv_res.RES3_BWD_IMPL:
            g2_level = 3

    if g2_level >= 3:
        obj5 = [[], [], ""]
        if rank == 0:
            try:
                ok5, ln5 = sr71_sconv_res.check_scale3(device, [int(hidden_c)], N=int(n_micro_tok))
                obj5 = [list(ok5 or []), list(ln5 or []), ""]
            except BaseException as e:
                traceback.print_exc()
                obj5 = [[], [], f"[scale3] check raised {type(e).__name__}: {e}"]
        if world > 1:
            dist.broadcast_object_list(obj5, src=0)
        if obj5[2]:
            raise RuntimeError(obj5[2])
        if rank == 0:
            for ln in obj5[1]:
                print(ln, flush=True)
                KP.note(ln)
                if log_fn is not None:
                    log_fn(ln)
        if int(hidden_c) in (obj5[0] or []):
            g2_level = 4

    kv_shapes = [(int(n_micro_tok), int(kv_c), int(hidden_c))]
    kv_obj = [{}, {}, {}, [], ""]
    if rank == 0:
        try:
            f_map, b_map, pk_map, kv_lines = {}, {}, {}, []
            for n_s, c_s, d_s in kv_shapes:
                f_kv, b_kv, kv_t = sr35_static_sconv_kv.select_kv_impl(n_s, c_s, device=device, warmup=6, iters=25, D=d_s)
                f_us = kv_t["fwd"].get(f_kv, float("nan"))
                b_us = kv_t["bwd"].get(b_kv, float("nan"))
                e2e = kv_t.get("e2e", {})
                use_pk = bool(e2e.get("packed", 1.0) > 0.5) if e2e else True
                f_map[(n_s, c_s)] = f_kv
                b_map[(n_s, c_s)] = b_kv
                pk_map[(c_s, d_s)] = use_pk
                msg = f"[sconv_kv] N={n_s} D={d_s} C_kv={c_s} fwd={f_kv}({f_us:.1f}us) bwd={b_kv}({b_us:.1f}us)"
                if e2e:
                    msg += f" e2e_unp={e2e['unpacked_us']:.1f}us e2e_pk={e2e['packed_us']:.1f}us pk_rel_f32={e2e['pk_rel_f32']:.2e} packed={'ON' if use_pk else 'OFF'}"
                kv_lines.append(msg)
            kv_obj = [f_map, b_map, pk_map, kv_lines, ""]
        except BaseException as e:
            traceback.print_exc()
            kv_obj = [{}, {}, {}, [], f"[sconv_kv] select_kv_impl raised {type(e).__name__}: {e}"]
    if world > 1:
        dist.broadcast_object_list(kv_obj, src=0)
    if kv_obj[4]:
        raise RuntimeError(kv_obj[4])
    v7_ac["kv_fwd"] = dict(kv_obj[0] or {})
    v7_ac["kv_bwd"] = dict(kv_obj[1] or {})
    v7_ac["kv_pk"] = dict(kv_obj[2] or {})
    for (n_s, c_s), f_kv in v7_ac["kv_fwd"].items():
        sr35_static_sconv_kv.FWD_KV_BY_NC[(n_s, c_s)] = f_kv
        sr35_static_sconv_kv.FWD_KV_BY_C[c_s] = f_kv
        sr35_static_sconv_kv.FWD_KV_IMPL = f_kv
    for (n_s, c_s), b_kv in v7_ac["kv_bwd"].items():
        sr35_static_sconv_kv.BWD_KV_BY_NC[(n_s, c_s)] = b_kv
        sr35_static_sconv_kv.BWD_KV_BY_C[c_s] = b_kv
        sr35_static_sconv_kv.BWD_KV_IMPL = b_kv
    for (c_s, d_s), use_pk in v7_ac["kv_pk"].items():
        sr35_static_sconv_kv.PACKED_KV_BY_CD[(c_s, d_s)] = bool(use_pk)
        sr35_static_sconv_kv.PACKED_KV_BY_C[c_s] = bool(use_pk)
    if rank == 0:
        for msg in (kv_obj[3] or []):
            print(msg, flush=True)
            KP.note(msg)
            if log_fn is not None:
                log_fn(msg)
    return g2_level, v7_ac


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frac", type=float, default=FRAC)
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
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument("--kernel_set", default="auto", choices=["auto", "gd_joint_opt", "v2_base"])
    ap.add_argument("--shape", default="1_2b", choices=["130m", "300m", "520m", "1_2b"])
    ap.add_argument("--abba_steps", type=int, default=40)
    ap.add_argument("--long_steps", type=int, default=200)
    args = ap.parse_args()

    # Apply 1.2B ladder defaults on full-sequence judge runs (`seq_len == 32768`),
    # keeping miniature CPU preflight (`--seq_len 1024 --layers 2 --batch 2 --micro 1`) lightweight.
    cli_flags = {tok.split("=", 1)[0] for tok in sys.argv[1:] if tok.startswith("--")}
    if int(args.seq_len) == 32768:
        shape_key = str(args.shape).strip()
        if shape_key in LADDER_CONFIGS:
            for k, v in LADDER_CONFIGS[shape_key].items():
                if f"--{k}" not in cli_flags:
                    setattr(args, k, v)
    else:
        if "--shape" not in cli_flags:
            args.shape = "130m"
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
    save_err = [0, ""]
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
            save_err = [1, f"{type(exc).__name__}: {exc}"]
    if world > 1:
        dist.broadcast_object_list(save_err, src=0)
    if save_err[0] != 0:
        raise RuntimeError(f"save_submission_checkpoint failed on rank 0: {save_err[1]}")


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
        torch._dynamo.config.cache_size_limit = 256
        if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
            torch._dynamo.config.accumulated_cache_size_limit = 512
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

        raw_shape = (args.shape or "1_2b").strip().lower().replace(".", "_")
        size_key = raw_shape if raw_shape in M.SIZE_KERNEL_SET else "130m"
        kernel_set = M.configure_kernel_set(args.kernel_set, size=size_key)
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sr71_sconv_res.patch(M)
        sr24_dyn_sconv.patch(M)

        is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
        is_full_seq_cuda = (device.type == "cuda" and T == 32768)

        hid_c = int(args.hidden)
        kv_h = int(args.kv_heads)
        hd_d = int(args.head_dim)
        kv_c = kv_h * hd_d

        sconv_bwd_choice: dict = {}
        dyn_fwd_choice: dict = {}
        dyn_bwd_choice: dict = {}
        v7_ac: dict = {"res_fwd": {}, "res_bwd": {}, "res3_bwd": {}, "kv_fwd": {}, "kv_bwd": {}, "kv_pk": {}}
        g2_level_main = 4

        if device.type == "cuda" and kernel_set != "v2_base":
            cs_list = sorted({hid_c, kv_c})
            obj = [{}, [], ""]
            if rank == 0:
                try:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                    obj = [ch, ln, ""]
                except BaseException as e:
                    traceback.print_exc()
                    obj = [{}, [], f"[static_sconv] select_bwd_impl raised {type(e).__name__}: {e}"]
            if world > 1:
                dist.broadcast_object_list(obj, src=0)
            if obj[2]:
                raise RuntimeError(obj[2])
            sconv_bwd_choice, sconv_bwd_lines = obj[0], obj[1]
            inkling_static_sconv.BWD_IMPL.clear()
            inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
            if rank == 0:
                for line in sconv_bwd_lines:
                    print(line, flush=True)

            g2_level_main, v7_ac = _select_a4_part_ac_cuda(
                device, rank, world, hid_c, kv_c, N_micro, _record_a4_line
            )

            cur_dyn_shape = (int(N_micro), kv_h, hd_d, hid_c)
            dyn_shapes = list(LADDER_DYN_SHAPES) if is_smoke_lane else [cur_dyn_shape]
            if cur_dyn_shape not in dyn_shapes:
                dyn_shapes.append(cur_dyn_shape)
            d_obj = [{}, {}, [], ""]
            if rank == 0:
                try:
                    f_ch, b_ch, d_ln = sr24_dyn_sconv.select_impl(device, dyn_shapes, N=N_micro, iters=25)
                    d_obj = [f_ch, b_ch, d_ln, ""]
                except BaseException as e:
                    traceback.print_exc()
                    d_obj = [{}, {}, [], f"[dyn_sconv] select_impl raised {type(e).__name__}: {e}"]
            if world > 1:
                dist.broadcast_object_list(d_obj, src=0)
            if d_obj[3]:
                raise RuntimeError(d_obj[3])
            dyn_fwd_choice, dyn_bwd_choice, dyn_lines = dict(d_obj[0]), dict(d_obj[1]), d_obj[2]
            sr24_dyn_sconv.FWD_IMPL.clear()
            sr24_dyn_sconv.FWD_IMPL.update(dyn_fwd_choice)
            sr24_dyn_sconv.BWD_IMPL.clear()
            sr24_dyn_sconv.BWD_IMPL.update(dyn_bwd_choice)
            if rank == 0:
                for line in dyn_lines:
                    print(line, flush=True)
                    KP.note(line)
                    _record_a4_line(line)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        else:
            inkling_static_sconv.BWD_IMPL.clear()
            g2_level_main = 0

        # Activate exact live 1.2B (`w7880`) stack (`gd_a2` + `sr43_sac_ckpt` `sac_full`) when `act_ckpt=1`
        if bool(args.act_ckpt) and kernel_set != "v2_base" and device.type == "cuda":
            M.inkling_attn_fused.set_kernel_set("gd_a2")
            sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(args.compile))
            inkling_ckpt.set_mode("sac_full")

        def _apply_12b_arm(arm: str) -> None:
            """Zero-recompile 1.2B A4 arm switcher (`live_v2` vs `v7_partB_only` vs `v7_all`)."""
            if kernel_set == "v2_base" or device.type != "cuda":
                M.set_a4_enabled(False, g2_level=0)
                return
            M.G2_EPILOGUE = True
            M.G2_KERNEL = True
            M.G2_BWD2 = min(int(g2_level_main), 3)
            M.G2_BOUNDARY = bool(int(g2_level_main) >= 4)
            sr24_dyn_sconv.set_mode(1)

            dyn_keys = (
                ("kv", int(N_micro), kv_h, hd_d),
                ("kv", kv_h, hd_d),
                (int(N_micro), kv_h, hd_d),
                (kv_h, hd_d),
            )

            if arm in ("live_v2", "v7_partB_only"):
                # Exact `ea0ce6adb` + `#dbc99fe #25` live `w7880` Part A & Part C & Part B forward
                sr71_sconv_res.RES_FWD_IMPL[hid_c] = "tile_16x64w4"
                sr71_sconv_res.RES_BWD_IMPL.update(v7_ac["res_bwd"])
                sr71_sconv_res.RES3_BWD_IMPL[hid_c] = "r64_c256w2"
                sr71_sconv_res.USE_FUSED_DW_REDUCE = False

                M.set_kv_sconv_mode(True, packed=False)
                sr35_static_sconv_kv.FWD_KV_BY_NC[(int(N_micro), kv_c)] = "split_u4_r128_bc128_w4"
                sr35_static_sconv_kv.FWD_KV_BY_C[kv_c] = "split_u4_r128_bc128_w4"
                sr35_static_sconv_kv.FWD_KV_IMPL = "split_u4_r128_bc128_w4"
                sr35_static_sconv_kv.BWD_KV_BY_NC[(int(N_micro), kv_c)] = "split_u4_r128_bc128_w4"
                sr35_static_sconv_kv.BWD_KV_BY_C[kv_c] = "split_u4_r128_bc128_w4"
                sr35_static_sconv_kv.BWD_KV_IMPL = "split_u4_r128_bc128_w4"
                sr35_static_sconv_kv.USE_FUSED_DW_KV_REDUCE = False

                for dk in dyn_keys:
                    sr24_dyn_sconv.FWD_IMPL[dk] = "scan_r16_u4_w1"
                if arm == "live_v2":
                    for dk in dyn_keys:
                        sr24_dyn_sconv.BWD_IMPL[dk] = "scan_r32_u1_w1_s2"
                    sr24_dyn_sconv.USE_FUSED_DSW_REDUCE = False
                else:
                    # `v7_partB_only`: ONLY upgrade Part B backward to zero-atomic 2-launch `w4_mr64` + fused reduce!
                    sr24_dyn_sconv.BWD_IMPL.update(dyn_bwd_choice)
                    sr24_dyn_sconv.USE_FUSED_DSW_REDUCE = True
            elif arm == "v7_all":
                sr71_sconv_res.RES_FWD_IMPL.clear()
                sr71_sconv_res.RES_FWD_IMPL.update(v7_ac["res_fwd"])
                sr71_sconv_res.RES_BWD_IMPL.clear()
                sr71_sconv_res.RES_BWD_IMPL.update(v7_ac["res_bwd"])
                sr71_sconv_res.RES3_BWD_IMPL.clear()
                sr71_sconv_res.RES3_BWD_IMPL.update(v7_ac["res3_bwd"])
                sr71_sconv_res.USE_FUSED_DW_REDUCE = True

                v7_pk = bool(v7_ac["kv_pk"].get((kv_c, hid_c), True))
                M.set_kv_sconv_mode(True, packed=v7_pk)
                for (n_s, c_s), f_kv in v7_ac["kv_fwd"].items():
                    sr35_static_sconv_kv.FWD_KV_BY_NC[(n_s, c_s)] = f_kv
                    sr35_static_sconv_kv.FWD_KV_BY_C[c_s] = f_kv
                    sr35_static_sconv_kv.FWD_KV_IMPL = f_kv
                for (n_s, c_s), b_kv in v7_ac["kv_bwd"].items():
                    sr35_static_sconv_kv.BWD_KV_BY_NC[(n_s, c_s)] = b_kv
                    sr35_static_sconv_kv.BWD_KV_BY_C[c_s] = b_kv
                    sr35_static_sconv_kv.BWD_KV_IMPL = b_kv
                sr35_static_sconv_kv.USE_FUSED_DW_KV_REDUCE = True

                sr24_dyn_sconv.FWD_IMPL.clear()
                sr24_dyn_sconv.FWD_IMPL.update(dyn_fwd_choice)
                sr24_dyn_sconv.BWD_IMPL.clear()
                sr24_dyn_sconv.BWD_IMPL.update(dyn_bwd_choice)
                sr24_dyn_sconv.USE_FUSED_DSW_REDUCE = True
            else:
                raise ValueError(f"Unknown 1.2B arm: {arm!r}")

        _apply_12b_arm("v7_all" if (device.type == "cuda" and kernel_set != "v2_base") else "live_v2")
        if rank == 0 and device.type == "cuda":
            stk_rec = {
                "shape": raw_shape,
                "attn_kernel_set": getattr(M.inkling_attn_fused, "ACTIVE_KERNEL_SET", None),
                "ckpt_mode": getattr(inkling_ckpt, "MODE", None),
                "a4_g2_epilogue": bool(M.G2_EPILOGUE),
                "a4_g2_kernel": bool(M.G2_KERNEL),
                "a4_g2_bwd2": int(M.G2_BWD2),
                "a4_g2_boundary": bool(M.G2_BOUNDARY),
                "v7_dyn_fwd": dyn_fwd_choice.get(("kv", int(N_micro), kv_h, hd_d)),
                "v7_dyn_bwd": dyn_bwd_choice.get(("kv", int(N_micro), kv_h, hd_d)),
                "v7_res_fwd": v7_ac["res_fwd"].get(hid_c),
                "v7_res3_bwd": v7_ac["res3_bwd"].get(hid_c),
                "v7_kv_fwd": v7_ac["kv_fwd"].get((int(N_micro), kv_c)),
                "v7_kv_bwd": v7_ac["kv_bwd"].get((int(N_micro), kv_c)),
                "v7_kv_packed": v7_ac["kv_pk"].get((kv_c, hid_c)),
            }
            ln_stk = "[a4_12b_stack_verify] " + json.dumps(stk_rec)
            print(ln_stk, flush=True)
            KP.note(ln_stk)
            _record_a4_line(ln_stk)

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

        def _seed_train_rng():
            s = 133700 + args.seed * 100 + rank
            torch.manual_seed(s)
            np.random.seed(s)
            if device.type == "cuda":
                torch.cuda.manual_seed(s)

        def _reset_to_init():
            nonlocal mtp_opt
            model.init_weights(args.seed)
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            mtp_mod.init_weights(args.seed)
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            if gW_acc is not None:
                gW_acc.zero_()
            opt.reset_from_model()
            opt.zero_grads()

        # Untimed Triton/Inductor compile warmup (`lr=0`) across BOTH pre-compiled sliding-KV graphs
        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            for w_arm in ("live_v2", "v7_all"):
                _apply_12b_arm(w_arm)
                model.train()
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                _reset_to_init()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        compile_s = round(time.perf_counter() - t_comp0, 2)

        def _run_unclocked_arm(arm_name: str, pass_tag: str, n_steps: int, skip_warm: int) -> dict:
            _reset_to_init()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            _seed_train_rng()
            _apply_12b_arm(arm_name)
            arm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            model.train()
            evs = [
                (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                for _ in range(n_steps)
            ]
            losses_all = []
            win_losses = []
            t_w = time.perf_counter()
            n_w = 0
            for idx in range(n_steps):
                a_ids, a_cats = arm_loader.next(device)
                s_1 = idx + 1
                e0, e1 = evs[idx]
                with KP.step(pass_tag, "prof" if s_1 == min(25, n_steps) else None, rank):
                    e0.record()
                    a_loss, a_nll, a_lrf, _ = run_step(a_ids, a_cats, step_1idx=s_1, zero_lr=False)
                    e1.record()
                losses_all.append(a_loss.detach().float())
                win_losses.append(a_loss)
                n_w += 1
                if s_1 % args.log_every == 0 or s_1 <= 2 or s_1 == n_steps:
                    ls_v = torch.stack(win_losses).float().mean().item()
                    dt_v = (time.perf_counter() - t_w) / max(1, n_w)
                    if rank == 0:
                        mem_a = torch.cuda.max_memory_allocated(device) / (2 ** 30)
                        mem_r = torch.cuda.max_memory_reserved(device) / (2 ** 30)
                        print(
                            json.dumps({
                                "pass": pass_tag,
                                "arm": arm_name,
                                "step": s_1,
                                "loss": round(ls_v, 6),
                                "args_nll": round(a_nll, 6),
                                "step_ms": round(dt_v * 1000.0, 2),
                                "alloc_gb": round(mem_a, 2),
                                "rsv_gb": round(mem_r, 2),
                            }),
                            flush=True,
                        )
                    if not math.isfinite(ls_v):
                        raise SystemExit(f"non-finite {pass_tag} loss at step {s_1}")
                    win_losses, t_w, n_w = [], time.perf_counter(), 0
            arm_loader.stop()
            torch.cuda.synchronize()

            loc_ms = [float(e0.elapsed_time(e1)) for (e0, e1) in evs]
            loc_tail = loc_ms[skip_warm:] if len(loc_ms) > skip_warm else loc_ms
            loc_med = statistics.median(loc_tail)
            ms_t = torch.tensor(loc_ms, dtype=torch.float64, device=device)
            med_t = torch.tensor([loc_med], dtype=torch.float64, device=device)
            ls_t = torch.stack(losses_all).to(torch.float64)
            mem_t = torch.tensor(
                [torch.cuda.max_memory_allocated(device) / (2 ** 30), torch.cuda.max_memory_reserved(device) / (2 ** 30)],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(med_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(ls_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            step_max_ms = ms_t.cpu().tolist()
            tail = step_max_ms[skip_warm:] if len(step_max_ms) > skip_warm else step_max_ms
            return {
                "arm": arm_name,
                "pass": pass_tag,
                "steps": n_steps,
                "skip_warm": skip_warm if len(step_max_ms) > skip_warm else 0,
                "med_max_rank_ms": float(statistics.median(tail)),
                "max_rank_med_ms": float(med_t.item()),
                "p10_ms": float(np.percentile(tail, 10)),
                "p90_ms": float(np.percentile(tail, 90)),
                "step_max_ms": step_max_ms,
                "losses": ls_t.cpu().tolist(),
                "peak_alloc_gb": float(mem_t[0].item()),
                "peak_rsv_gb": float(mem_t[1].item()),
            }

        def _summarize_abba(exp_tag: str, cand_arm: str, rA: dict, rB: dict, rC: dict, rD: dict) -> dict:
            a_ms, d_ms = rA["med_max_rank_ms"], rD["med_max_rank_ms"]
            b_ms, c_ms = rB["med_max_rank_ms"], rC["med_max_rank_ms"]
            ref_ms = 0.5 * (a_ms + d_ms)
            cand_ms = 0.5 * (b_ms + c_ms)
            delta_ms = ref_ms - cand_ms
            speedup = ref_ms / max(1e-9, cand_ms)

            n_c = min(len(rA["losses"]), len(rB["losses"]), len(rC["losses"]), len(rD["losses"]))
            ad_diffs = [abs(rA["losses"][i] - rD["losses"][i]) for i in range(n_c)]
            bc_diffs = [abs(rB["losses"][i] - rC["losses"][i]) for i in range(n_c)]
            cross_pairs = {
                "AB": [abs(rA["losses"][i] - rB["losses"][i]) for i in range(n_c)],
                "AC": [abs(rA["losses"][i] - rC["losses"][i]) for i in range(n_c)],
                "DB": [abs(rD["losses"][i] - rB["losses"][i]) for i in range(n_c)],
                "DC": [abs(rD["losses"][i] - rC["losses"][i]) for i in range(n_c)],
            }
            cross_max_by_pair = {k: float(max(v)) for k, v in cross_pairs.items()}
            largest_cross = max(cross_max_by_pair.values())
            step1_cross_max = max(v[0] for v in cross_pairs.values())
            final_cross_max = max(v[-1] for v in cross_pairs.values())
            ref_rsv = max(rA["peak_rsv_gb"], rD["peak_rsv_gb"])
            cand_rsv = max(rB["peak_rsv_gb"], rC["peak_rsv_gb"])
            ref_alloc = max(rA["peak_alloc_gb"], rD["peak_alloc_gb"])
            cand_alloc = max(rB["peak_alloc_gb"], rC["peak_alloc_gb"])

            rec = {
                "experiment": exp_tag,
                "ref_arm": "live_v2",
                "cand_arm": cand_arm,
                "steps": n_c,
                "skip_warm": rA["skip_warm"],
                "A_ms": round(a_ms, 3),
                "B_ms": round(b_ms, 3),
                "C_ms": round(c_ms, 3),
                "D_ms": round(d_ms, 3),
                "ref_mean_ms": round(ref_ms, 3),
                "cand_mean_ms": round(cand_ms, 3),
                "delta_ms_per_step": round(delta_ms, 3),
                "speedup_x": round(speedup, 5),
                "rerun_AD_max_dL": float(f"{max(ad_diffs):.6e}"),
                "rerun_AD_step1_dL": float(f"{ad_diffs[0]:.6e}"),
                "rerun_AD_final_dL": float(f"{ad_diffs[-1]:.6e}"),
                "rerun_BC_max_dL": float(f"{max(bc_diffs):.6e}"),
                "rerun_BC_step1_dL": float(f"{bc_diffs[0]:.6e}"),
                "rerun_BC_final_dL": float(f"{bc_diffs[-1]:.6e}"),
                "cross_max_by_pair": {k: float(f"{v:.6e}") for k, v in cross_max_by_pair.items()},
                "largest_cross_dL": float(f"{largest_cross:.6e}"),
                "step1_cross_max_dL": float(f"{step1_cross_max:.6e}"),
                "final_cross_max_dL": float(f"{final_cross_max:.6e}"),
                "ref_peak_alloc_gb": round(ref_alloc, 3),
                "cand_peak_alloc_gb": round(cand_alloc, 3),
                "ref_peak_reserved_gb": round(ref_rsv, 3),
                "cand_peak_reserved_gb": round(cand_rsv, 3),
                "pass_rerun_not_widened": bool(max(bc_diffs) <= max(max(ad_diffs), 2.2e-4)),
            }
            if rank == 0:
                ln1 = (
                    f"[a4_12b_abba] {exp_tag} ({cand_arm} vs live_v2, {n_c} steps, skip {rA['skip_warm']}): "
                    f"live_v2={ref_ms:.2f} ms (A={a_ms:.2f}, D={d_ms:.2f}) -> "
                    f"{cand_arm}={cand_ms:.2f} ms (B={b_ms:.2f}, C={c_ms:.2f}) | "
                    f"delta={-delta_ms:+.2f} ms/step ({speedup:.4f}x) | "
                    f"rsv_mem={ref_rsv:.2f}->{cand_rsv:.2f} GiB (alloc {ref_alloc:.2f}->{cand_alloc:.2f} GiB)"
                )
                ln2 = (
                    f"[a4_12b_abba_parity] {exp_tag}: rerun_AD_max={max(ad_diffs):.3e} "
                    f"rerun_BC_max={max(bc_diffs):.3e} | step1_cross_max={step1_cross_max:.3e} "
                    f"largest_cross={largest_cross:.3e} (AB={cross_max_by_pair['AB']:.3e}, "
                    f"AC={cross_max_by_pair['AC']:.3e}, DB={cross_max_by_pair['DB']:.3e}, DC={cross_max_by_pair['DC']:.3e})"
                )
                print(ln1, flush=True)
                print(ln2, flush=True)
                KP.note(ln1)
                KP.note(ln2)
                _record_a4_line(ln1)
                _record_a4_line(ln2)
            return rec

        live_12b_report: dict = {"shape": raw_shape, "compile_s": compile_s}

        if is_full_seq_cuda and is_smoke_lane:
            # Smoke lane (`<= 450s` wall cap): 5-step 3-arm probe (`live_v2`, `v7_partB_only`, `v7_all`) + 20s clocked train
            s_ref = _run_unclocked_arm("live_v2", "smoke_live_v2", n_steps=5, skip_warm=2)
            s_pb = _run_unclocked_arm("v7_partB_only", "smoke_v7_partB", n_steps=5, skip_warm=2)
            s_all = _run_unclocked_arm("v7_all", "smoke_v7_all", n_steps=5, skip_warm=2)
            if rank == 0:
                pb_d1 = abs(s_pb["losses"][0] - s_ref["losses"][0])
                pb_dm = max(abs(a - b) for a, b in zip(s_pb["losses"], s_ref["losses"]))
                all_d1 = abs(s_all["losses"][0] - s_ref["losses"][0])
                all_dm = max(abs(a - b) for a, b in zip(s_all["losses"], s_ref["losses"]))
                smoke_rec = {
                    "live_v2_ms": round(s_ref["med_max_rank_ms"], 2),
                    "v7_partB_only_ms": round(s_pb["med_max_rank_ms"], 2),
                    "v7_all_ms": round(s_all["med_max_rank_ms"], 2),
                    "partB_step1_dL": float(f"{pb_d1:.4e}"),
                    "partB_max5_dL": float(f"{pb_dm:.4e}"),
                    "v7all_step1_dL": float(f"{all_d1:.4e}"),
                    "v7all_max5_dL": float(f"{all_dm:.4e}"),
                    "live_v2_rsv_gb": round(s_ref["peak_rsv_gb"], 2),
                    "v7_partB_rsv_gb": round(s_pb["peak_rsv_gb"], 2),
                    "v7_all_rsv_gb": round(s_all["peak_rsv_gb"], 2),
                }
                live_12b_report["smoke_probe"] = smoke_rec
                ln_sm = "[a4_12b_smoke_probe] " + json.dumps(smoke_rec)
                print(ln_sm, flush=True)
                KP.note(ln_sm)
                _record_a4_line(ln_sm)
            _reset_to_init()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        ref_200_res = None
        if is_full_seq_cuda and not is_smoke_lane:
            abba_n = max(12, int(args.abba_steps))
            abba_skip = min(10, abba_n // 3)
            # ABBA #1: `v7_partB_only` vs `live_v2` (exact ~35-line deterministic Part B backward diff)
            r1_A = _run_unclocked_arm("live_v2", "abba1_A_live_v2", n_steps=abba_n, skip_warm=abba_skip)
            r1_B = _run_unclocked_arm("v7_partB_only", "abba1_B_v7_partB", n_steps=abba_n, skip_warm=abba_skip)
            r1_C = _run_unclocked_arm("v7_partB_only", "abba1_C_v7_partB", n_steps=abba_n, skip_warm=abba_skip)
            r1_D = _run_unclocked_arm("live_v2", "abba1_D_live_v2", n_steps=abba_n, skip_warm=abba_skip)
            live_12b_report["abba_v7_partB_only"] = _summarize_abba("ABBA_partB_only", "v7_partB_only", r1_A, r1_B, r1_C, r1_D)

            # ABBA #2: `v7_all` vs `live_v2` (full Wave-3 Part A + Part B + Part C)
            r2_A = _run_unclocked_arm("live_v2", "abba2_A_live_v2", n_steps=abba_n, skip_warm=abba_skip)
            r2_B = _run_unclocked_arm("v7_all", "abba2_B_v7_all", n_steps=abba_n, skip_warm=abba_skip)
            r2_C = _run_unclocked_arm("v7_all", "abba2_C_v7_all", n_steps=abba_n, skip_warm=abba_skip)
            r2_D = _run_unclocked_arm("live_v2", "abba2_D_live_v2", n_steps=abba_n, skip_warm=abba_skip)
            live_12b_report["abba_v7_all"] = _summarize_abba("ABBA_v7_all", "v7_all", r2_A, r2_B, r2_C, r2_D)

            # 200-step Rule-12 reference pass (`live_v2`) before clocked 200-step `v7_all` pass
            long_n = max(40, int(args.long_steps))
            ref_200_res = _run_unclocked_arm("live_v2", "long200_live_v2", n_steps=long_n, skip_warm=20)
            _reset_to_init()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        _apply_12b_arm("v7_all" if (device.type == "cuda" and kernel_set != "v2_base") else "live_v2")
        _seed_train_rng()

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
        wall_stop_s = max(30.0, hard_wall_s - float(args.wall_reserve_s))

        pc = model.param_counts()
        tok_step = B * T
        if is_full_seq_cuda and is_smoke_lane:
            step_cap = min(total_steps, 20)
        elif is_full_seq_cuda and not is_smoke_lane:
            step_cap = min(total_steps, max(40, int(args.long_steps)))
        else:
            step_cap = total_steps

        if rank == 0:
            try:
                os.makedirs(args.out, exist_ok=True)
                plan = {
                    "variant": "a4_v7_live12b",
                    "shape": raw_shape,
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
                    "step_cap": step_cap,
                    "seed": args.seed,
                    "kernel_set": kernel_set,
                    "attn_kernel_set": getattr(M.inkling_attn_fused, "ACTIVE_KERNEL_SET", None),
                    "ckpt_mode": getattr(inkling_ckpt, "MODE", None),
                    "budget_seconds": raw_budget_s,
                    "hard_wall_seconds": hard_wall_s,
                }
                with open(os.path.join(args.out, "plan.json"), "w", encoding="utf-8") as f:
                    json.dump(plan, f, indent=2)
                print("PLAN", json.dumps(plan), flush=True)
                logf = open(os.path.join(args.out, "train_log.jsonl"), "w", buffering=1, encoding="utf-8")
            except Exception:
                traceback.print_exc()

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        cand_ev_cap = min(step_cap, 250) if device.type == "cuda" else 0
        cand_ev = [
            (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
            for _ in range(cand_ev_cap)
        ]
        cand_losses_all = []

        while step < step_cap:
            ids_bl, cats_bl = loader.next(device)
            clock.start()
            with KP.step("clocked_v7_all", "prof" if (step + 1 == 25 and device.type == "cuda") else None, rank):
                if step < cand_ev_cap:
                    e0, e1 = cand_ev[step]
                    e0.record()
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
                    e1.record()
                    cand_losses_all.append(loss.detach().float())
                else:
                    loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            go = clock.stop()
            step += 1
            losses.append(loss)
            n_log += 1

            if step % args.log_every == 0 or step <= 3 or step == step_cap or not go:
                ls = torch.stack(losses).float().mean().item()
                dt = (time.perf_counter() - t_log) / max(1, n_log)
                if rank == 0:
                    mem_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
                    rsv_gb = (torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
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
                        "rsv_gb": round(rsv_gb, 2),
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
                stop_reason = "max_steps" if step_cap < total_steps else "completed_frac"
                break
            if step % 5 == 0:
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

        n_rec = min(step, cand_ev_cap)
        if device.type == "cuda" and n_rec > 0:
            torch.cuda.synchronize()
            cand_local_ms = [float(cand_ev[i][0].elapsed_time(cand_ev[i][1])) for i in range(n_rec)]
            cand_local_med = statistics.median(cand_local_ms[20:] if len(cand_local_ms) > 20 else cand_local_ms)
            cand_ms_t = torch.tensor(cand_local_ms, dtype=torch.float64, device=device)
            cand_med_t = torch.tensor([cand_local_med], dtype=torch.float64, device=device)
            cand_loss_t = torch.stack(cand_losses_all[:n_rec]).to(torch.float64)
            cand_mem_t = torch.tensor(
                [torch.cuda.max_memory_allocated(device) / (2 ** 30), torch.cuda.max_memory_reserved(device) / (2 ** 30)],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(cand_ms_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(cand_med_t, op=dist.ReduceOp.MAX)
                dist.all_reduce(cand_loss_t, op=dist.ReduceOp.AVG)
                dist.all_reduce(cand_mem_t, op=dist.ReduceOp.MAX)
            cand_step_max_ms = cand_ms_t.cpu().tolist()
            cand_losses_global = cand_loss_t.cpu().tolist()
            cand_peak_gb = float(cand_mem_t[0].item())
            cand_peak_rsv_gb = float(cand_mem_t[1].item())
            cand_tail = cand_step_max_ms[20:] if len(cand_step_max_ms) > 20 else cand_step_max_ms
            cand_med_ms = statistics.median(cand_tail)

            if rank == 0:
                if ref_200_res is not None:
                    n_cmp = min(len(ref_200_res["losses"]), len(cand_losses_global))
                    ref_tail = ref_200_res["step_max_ms"][20:n_cmp] if n_cmp > 20 else ref_200_res["step_max_ms"][:n_cmp]
                    ref_med_ms = statistics.median(ref_tail)
                    c_tail = cand_step_max_ms[20:n_cmp] if n_cmp > 20 else cand_step_max_ms[:n_cmp]
                    c_med_ms = statistics.median(c_tail)
                    diffs = [abs(cand_losses_global[i] - ref_200_res["losses"][i]) for i in range(n_cmp)]
                    step1_dl = diffs[0]
                    max_dl = max(diffs)
                    max_dl_step = int(diffs.index(max_dl) + 1)
                    final_dl = diffs[-1]
                    tail10_dl = abs(
                        sum(cand_losses_global[max(0, n_cmp - 10):n_cmp]) / min(10, n_cmp)
                        - sum(ref_200_res["losses"][max(0, n_cmp - 10):n_cmp]) / min(10, n_cmp)
                    )
                    delta_ms = ref_med_ms - c_med_ms
                    speedup = ref_med_ms / max(1e-9, c_med_ms)
                    long_rec = {
                        "steps_compared": n_cmp,
                        "live_v2_med_ms": round(ref_med_ms, 3),
                        "v7_all_med_ms": round(c_med_ms, 3),
                        "delta_ms_per_step": round(delta_ms, 3),
                        "speedup_x": round(speedup, 5),
                        "step1_abs_dloss": float(f"{step1_dl:.6e}"),
                        "max_abs_dloss": float(f"{max_dl:.6e}"),
                        "max_abs_dloss_step": max_dl_step,
                        "final_abs_dloss": float(f"{final_dl:.6e}"),
                        "tail10_abs_dloss": float(f"{tail10_dl:.6e}"),
                        "live_v2_peak_rsv_gb": round(ref_200_res["peak_rsv_gb"], 3),
                        "v7_all_peak_rsv_gb": round(cand_peak_rsv_gb, 3),
                        "live_v2_peak_alloc_gb": round(ref_200_res["peak_alloc_gb"], 3),
                        "v7_all_peak_alloc_gb": round(cand_peak_gb, 3),
                    }
                    live_12b_report["long200_v7_all_vs_live_v2"] = long_rec
                    ln_l1 = (
                        f"[a4_12b_200step] v7_all vs live_v2 ({n_cmp} steps, skip 20): "
                        f"live_v2={ref_med_ms:.2f} -> v7_all={c_med_ms:.2f} ms/step "
                        f"(delta={-delta_ms:+.2f} ms/step, {speedup:.4f}x) | "
                        f"rsv_mem={ref_200_res['peak_rsv_gb']:.2f}->{cand_peak_rsv_gb:.2f} GiB"
                    )
                    ln_l2 = (
                        f"[a4_12b_200step_parity] steps={n_cmp} | step1 |dL|={step1_dl:.3e} "
                        f"| max |dL|={max_dl:.5f}@{max_dl_step} | final |dL|={final_dl:.5f} "
                        f"| tail10 |dL|={tail10_dl:.5f}"
                    )
                    print(ln_l1, flush=True)
                    print(ln_l2, flush=True)
                    KP.note(ln_l1)
                    KP.note(ln_l2)
                    _record_a4_line(ln_l1)
                    _record_a4_line(ln_l2)
                else:
                    ln_c = (
                        f"[a4_12b_clocked] steps={n_rec} med_max_rank={cand_med_ms:.2f} ms/step "
                        f"| alloc={cand_peak_gb:.2f} GiB rsv={cand_peak_rsv_gb:.2f} GiB"
                    )
                    print(ln_c, flush=True)
                    KP.note(ln_c)
                    _record_a4_line(ln_c)

                try:
                    with open(os.path.join(args.out, "a4_12b_live_results.json"), "w", encoding="utf-8") as f:
                        json.dump(live_12b_report, f, indent=2)
                except Exception:
                    traceback.print_exc()

        active_attn_ks = getattr(M.inkling_attn_fused, "ACTIVE_KERNEL_SET", "stock")
        meta_end = {
            "variant": "v1_130m",
            "size": size_key,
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
            "a4_enabled": bool(device.type == "cuda" and kernel_set != "v2_base"),
            "attn_kernel_set": active_attn_ks if device.type == "cuda" else "stock",
            "ctok_path": os.path.basename(ctok_path),
        }
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)

        if rank == 0:
            try:
                if hasattr(M, "inkling_attn_fused") and hasattr(M.inkling_attn_fused, "_gl_atexit"):
                    M.inkling_attn_fused._gl_atexit()
                    if hasattr(M.inkling_attn_fused, "_GL_REPORT"):
                        M.inkling_attn_fused._GL_REPORT.clear()
                print("TRAIN_DONE", json.dumps(meta_end), flush=True)
                KP.report()
                _emit_a4_final_summary(force=True)
            except Exception:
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
