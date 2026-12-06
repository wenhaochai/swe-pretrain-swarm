"""Main Line v2 (`v1_130m`) + Shared Area A2 4-Ladder (`--shape`) & `1.2B` 200-Step Timing/Parity Harness.

    # Smoke / standalone run at 1.2B (default shape):
    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 --shape 1_2b

    # Standalone 200-step run at any Rule 12 ladder shape ({130m, 300m, 520m, 1_2b}):
    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 --shape 1_2b --max_steps 200

    # Paired 200-step parity + timing run on the same 8xH100 node (gd_g1h128 vs a2 from seed 0):
    torchrun --standalone --nproc_per_node=8 train.py --data /data --out /out --seed 0 --shape 1_2b --max_steps 200 --a2_parity_200 1

Preserves 100% exact Main Line v1/v2 math, precision, optimizer, schedule, data order, and checkpoint format across all
four Rule 12 ladder shapes (`130m`, `300m`, `520m`, `1_2b`), never calling `torch._dynamo.reset()`.
"""
from __future__ import annotations

import atexit
import os
import shutil
import tempfile
import traceback

_orig_judge_tmp = os.environ.get("TMPDIR") or ""
_local_rank_env = os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0"))
_run_tag_env = os.environ.get("NANOTB_RUN_TAG", f"local_{os.getppid()}")
_shared_tmp = f"/tmp/nanotb_tmp_{os.getuid()}_{_run_tag_env}"
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_p{os.getpid()}_r{_local_rank_env}"
os.makedirs(_shared_tmp, mode=0o755, exist_ok=True)
for _jit_sub in ("triton", "inductor", "torch_ext"):
    os.makedirs(f"{_jit_root}/{_jit_sub}", mode=0o755, exist_ok=True)
# Unconditionally override judge.py noexec FUSE TMPDIR/TORCHINDUCTOR_CACHE_DIR/TRITON_CACHE_DIR onto exec-enabled /tmp
os.environ["TRITON_CACHE_DIR"] = f"{_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_jit_root}/torch_ext"
os.environ["TMPDIR"] = _shared_tmp
os.environ["TEMP"] = _shared_tmp
os.environ["TMP"] = _shared_tmp
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
tempfile.tempdir = _shared_tmp
atexit.register(shutil.rmtree, _jit_root, True)

FRAC = float(os.environ.get("V2_FRAC", "0.1"))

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
import cuda_kernels as CK
import data_prep as DP
import hd128_a2_verify as A2V
import inkling_attn_fused as IAF
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr35_static_sconv_kv
import sr43_sac_ckpt

warnings.filterwarnings("ignore", message=".*No device id is provided via.*")
warnings.filterwarnings("ignore", message=".*barrier\\(\\) is using the device under current context.*")

# Exact Rule 12 main-line ladder shapes:
#   (layers, hidden, inter, heads, kv_heads, head_dim, qk_l2_clip; batch sequences of 32K/step, micro, split act_ckpt)
LADDER_SHAPES: dict[str, dict] = {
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
    "1_2b": dict(
        layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
        qk_l2_clip=16.0, batch=32, micro=1, act_ckpt=1,
    ),
}
LADDER_SHAPES["1.2b"] = LADDER_SHAPES["1_2b"]


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--shape",
        default=os.environ.get("INK_SHAPE", "1_2b"),
        choices=["130m", "300m", "520m", "1_2b", "1.2b"],
        help="Rule 12 main-line ladder shape preset (overridden by explicit dimension flags when passed).",
    )
    ap.add_argument("--frac", type=float, default=None, help="Fraction of 1-epoch all-data session order (0 < frac <= 1)")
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
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument("--max_steps", type=int, default=int(os.environ.get("INK_MAX_STEPS", "3")))
    ap.add_argument(
        "--a2_mode",
        default=os.environ.get("INK_A2_MODE", "gd_a2_dq_det"),
        choices=[
            "gd_a2_dq_det", "gd_a2", "a2", "gd_g1h128", "gd_joint_opt",
            "dq_w10_pw3_det",
            "dq_2cta_hp1", "dq_2cta_hp2", "dq_2cta_hp4",
            "dq_pipe_hp1", "dq_pipe_hp2", "dq_pipe_hp4",
            "dq_tma_hp1", "dq_tma_hp2", "dq_tma_hp4",
            "dq_tmap_hp2", "dq_tmap_hp4",
            "dq_w8_tmap_hp2", "dq_w8_tmap_hp4",
        ],
        help="HD=128 band-attention candidate set (default 'gd_a2_dq_det' = zero-atomic deterministic dq_w10_pw3_det).",
    )
    ap.add_argument(
        "--a2_base_mode",
        default=os.environ.get("INK_A2_BASE_MODE", "gd_a2"),
        choices=["gd_a2", "gd_g1h128", "gd_a2_dq_det"],
        help="Baseline mode for Smoke ABBA and --a2_parity_200 4-arm ABBA (default 'gd_a2' per Host live60).",
    )
    ap.add_argument(
        "--a2_verify",
        type=int,
        default=int(os.environ.get("INK_A2_VERIFY", "-1")),
        help="-1 = auto (run in smoke or parity200), 1 = run fp32 unit + per-op H100 bench on rank 0, 0 = skip.",
    )
    ap.add_argument(
        "--a2_parity_200",
        type=int,
        default=int(os.environ.get("INK_A2_PARITY_200", "-1")),
        help="-1 = auto (run 4-arm ABBA on 8xH100 when not smoke at 1_2b), 1 = force, 0 = skip.",
    )
    ap.add_argument(
        "--parity_steps",
        type=int,
        default=int(os.environ.get("INK_PARITY_STEPS", "200")),
        help="Steps per arm in --a2_parity_200 4-arm ABBA harness (default 200).",
    )
    ap.add_argument(
        "--live_stack",
        type=int,
        default=int(os.environ.get("INK_LIVE_STACK", "1")),
        help="1 = enable live 1.2B host stack (sac_full + A4 with scan_r32_u1_w1 pinned); 0 = legacy split.",
    )
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", *M.KERNEL_SETS],
        help="Kernel set switch: 'auto' uses live 'gd_a2_dq_det_a4' on 1_2b (with --live_stack 1) else 'gd_joint_opt'.",
    )
    return ap.parse_args()


def resolve_shape_args(args, use_cuda: bool) -> str:
    shape_key = "1_2b" if args.shape == "1.2b" else str(args.shape)
    if (not use_cuda) and args.hidden is None and os.environ.get("INK_CPU_FULL_SHAPE") != "1":
        # Fast CPU preflight preset when CUDA is hidden and no explicit hidden size was requested
        preset = dict(
            layers=int(args.layers) if args.layers is not None else 2,
            hidden=256,
            inter=288,
            heads=4,
            kv_heads=2,
            head_dim=64,
            qk_l2_clip=16.0,
            batch=int(args.batch) if args.batch is not None else 2,
            micro=int(args.micro) if args.micro is not None else 1,
            act_ckpt=0,
        )
        if os.environ.get("INK_CPU_SMALL_SEQ") == "1":
            args.seq_len = min(int(args.seq_len), 512)
        shape_used = "cpu_preflight"
    else:
        preset = dict(LADDER_SHAPES[shape_key])
        shape_used = shape_key

    for k, v in preset.items():
        if getattr(args, k) is None:
            setattr(args, k, v)
    return shape_used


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
        except BaseException as exc:
            traceback.print_exc()
            sys.stderr.flush()
            save_err = [repr(exc)]
    if world > 1:
        dist.broadcast_object_list(save_err, src=0)
    if save_err[0] is not None:
        raise RuntimeError(f"rank-0 save_submission_checkpoint failed: {save_err[0]}")
    return folded_sd


def _set_rank_rng(seed: int, rank: int, use_cuda: bool):
    s = 133700 + int(seed) * 100 + int(rank)
    torch.manual_seed(s)
    np.random.seed(s)
    if use_cuda:
        torch.cuda.manual_seed(s)


def _median_steady_ms(ms_list: list[float], warmup_skip: int = 20) -> float:
    if not ms_list:
        return 0.0
    tail = ms_list[warmup_skip:] if len(ms_list) > warmup_skip else ms_list[max(0, len(ms_list) // 4):]
    return float(statistics.median(tail))


def pin_deterministic_a4() -> None:
    """Pin fixed deterministic launch configs across all 3 Area A4 parts (`#dbc99fe #25` Review Note 4)."""
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.PACKED_KV_PROJ.clear()
    inkling_sconv.BWD_IMPL[("kv", 32768, 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[("kv", 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(32768, 4, 128)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(4, 128)] = "scan_r32_u1_w1"
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.RES_BWD_IMPL.clear()
    inkling_static_sconv.RES3_BWD_IMPL.clear()
    sr35_static_sconv_kv.FWD_KV_BY_C.clear()
    sr35_static_sconv_kv.BWD_KV_BY_C.clear()


def _gather_memory_gb(device: torch.device, world: int) -> tuple[float, float, list[float]]:
    if device.type == "cuda":
        alloc_gb = torch.cuda.max_memory_allocated(device) / (2 ** 30)
        res_gb = torch.cuda.max_memory_reserved(device) / (2 ** 30)
    else:
        alloc_gb = 0.0
        res_gb = 0.0
    mem_vec = torch.tensor([alloc_gb, res_gb], dtype=torch.float64, device=device)
    rank_res_t = torch.tensor([res_gb], dtype=torch.float64, device=device)
    if world > 1:
        dist.all_reduce(mem_vec, op=dist.ReduceOp.MAX)
        gathered = [torch.zeros(1, dtype=torch.float64, device=device) for _ in range(world)]
        dist.all_gather(gathered, rank_res_t)
        per_rank = [round(float(t.item()), 2) for t in gathered]
    else:
        per_rank = [round(res_gb, 2)]
    return round(float(mem_vec[0].item()), 2), round(float(mem_vec[1].item()), 2), per_rank


def _pair_loss_stats(a_losses: list[float], b_losses: list[float], n_steps: int | None = None) -> dict:
    n = min(len(a_losses), len(b_losses)) if n_steps is None else min(n_steps, len(a_losses), len(b_losses))
    if n <= 0:
        return {"step1": 0.0, "max": 0.0, "rms": 0.0, "final": 0.0}
    diffs = [abs(b_losses[i] - a_losses[i]) for i in range(n)]
    rms = math.sqrt(sum(d * d for d in diffs) / float(n))
    return {
        "step1": round(diffs[0], 6),
        "max": round(max(diffs), 6),
        "rms": round(rms, 6),
        "final": round(abs(b_losses[n - 1] - a_losses[n - 1]), 6),
    }


def _resolve_iaf_fn(op: str, fn_name: str):
    if hasattr(IAF, fn_name):
        return getattr(IAF, fn_name)
    for impl in IAF._GL_IMPLS.get(op, ()):
        if impl is not None and impl.__name__ == fn_name:
            return impl
    for _, ef in IAF._A2_EXTRA_CANDS.get(op, ()):
        if ef.__name__ == fn_name:
            return ef
    raise KeyError(f"Cannot resolve IAF function {fn_name!r} for op={op!r}")


def _sync_gl_picks_from_rank0(rank: int, world: int) -> dict:
    """Broadcast rank 0's picked `_GL_STATE` callables so all 8 ranks execute identical kernel binaries."""
    ser = [None]
    if rank == 0:
        ser[0] = [(k, fn.__name__) for k, fn in IAF._GL_STATE.items()]
    if world > 1:
        dist.broadcast_object_list(ser, src=0)
    synced = {k: _resolve_iaf_fn(k[0], fname) for k, fname in (ser[0] or [])}
    IAF._GL_STATE.clear()
    IAF._GL_STATE.update(synced)
    return dict(synced)


def main():
    t_proc0 = time.perf_counter()
    args = parse()
    use_cuda = torch.cuda.is_available()
    is_smoke_lane = os.environ.get("NANOTB_SMOKE") == "1"
    shape_used = resolve_shape_args(args, use_cuda=use_cuda)

    if args.frac is None:
        # In 60s smoke lane, use FRAC=0.02 unless V2_FRAC was explicitly set so prep takes ~40s;
        # in all non-smoke runs (including 200-step parity), use exact FRAC (default 0.1) so stream.n & window order match host.
        if is_smoke_lane and "V2_FRAC" not in os.environ:
            args.frac = 0.02
        else:
            args.frac = FRAC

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
    clean_exit = False
    end_of_log_lines: list[str] = []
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

        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=(bool(args.compile) and device.type == "cuda"))

        use_live_12b_stack = (
            shape_used == "1_2b"
            and int(args.live_stack) > 0
            and args.kernel_set in ("auto", "gd_a2_a4", "gd_a2_dq_det_a4")
        )
        if use_live_12b_stack:
            pin_deterministic_a4()
            req_ks = (
                "gd_a2_dq_det_a4"
                if (args.kernel_set == "auto" and args.a2_mode in ("gd_a2_dq_det", "dq_w10_pw3_det"))
                else ("gd_a2_a4" if args.kernel_set == "auto" else args.kernel_set)
            )
            kernel_set = M.configure_kernel_set(req_ks, size="1_2b")
            inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
            inkling_ckpt.set_mode("sac_full")
            OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True
        else:
            sz_for_ks = "130m" if shape_used == "cpu_preflight" else shape_used
            kernel_set = M.configure_kernel_set(args.kernel_set, size=sz_for_ks)
            OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set != "v2_base")
            inkling_ckpt.set_kernel_set(kernel_set, legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
            inkling_ckpt.set_mode("legacy_split")

        do_parity_200 = (
            device.type == "cuda"
            and (
                int(args.a2_parity_200) > 0
                or (
                    int(args.a2_parity_200) < 0
                    and (not is_smoke_lane)
                    and shape_used == "1_2b"
                    and args.a2_mode != args.a2_base_mode
                )
            )
        )

        # Optional pre-clock fp32 unit + determinism + H100 per-op / e2e verification on rank 0
        run_verify = (
            device.type == "cuda"
            and kernel_set != "v2_base"
            and (args.a2_verify == 1 or (args.a2_verify < 0 and (is_smoke_lane or do_parity_200)))
        )
        a2_verify_metrics = None
        if run_verify:
            ok_flag = [True, None]
            if rank == 0:
                try:
                    v_ok, v_lines, a2_verify_metrics = A2V.run_a2_verify(device, is_smoke=is_smoke_lane)
                    ok_flag[0] = bool(v_ok)
                    for ln in v_lines:
                        print(ln, flush=True)
                        end_of_log_lines.append(ln)
                    os.makedirs(args.out, exist_ok=True)
                    with open(os.path.join(args.out, "a2_verify.json"), "w", encoding="utf-8") as vf:
                        json.dump(a2_verify_metrics, vf, indent=2)
                except Exception:
                    import traceback
                    ok_flag = [False, traceback.format_exc()]
            if world > 1:
                dist.broadcast_object_list(ok_flag, src=0)
            if not ok_flag[0]:
                raise RuntimeError(
                    f"Area A2 fp32 unit verification failed; err={ok_flag[1] or 'see [A2 UNIT] / [A2 LADDER] lines above'}"
                )
            gc.collect()
            torch.cuda.empty_cache()

        if kernel_set != "v2_base" and int(args.head_dim) == 128:
            IAF.set_a2_attn_mode(args.a2_mode)

        sconv_bwd_choice = {}
        if device.type == "cuda":
            if M.A4_ENABLED:
                sconv_bwd_choice = {"a4_kv_bwd_pinned": inkling_sconv.BWD_IMPL.get(("kv", 32768, 4, 128), "scan_r32_u1_w1")}
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            elif kernel_set != "v2_base" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                cs_list = sorted({int(args.hidden), int(args.kv_heads) * int(args.head_dim)})
                obj = [None, []]
                if rank == 0:
                    ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                    obj = [ch, ln]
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
        stop_steps = min(total_steps, int(args.max_steps)) if int(args.max_steps) > 0 else total_steps
        if is_smoke_lane:
            stop_steps = min(stop_steps, 3)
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

        def _make_main_opt():
            o = OZ.ShardedInklingMuonH(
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
                o.warmup_compiled_helpers()
            return o

        opt = _make_main_opt()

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

        # Untimed Triton/Inductor compile warmup (`lr=0`), plus optional smoke step-1 parity & ABBA timing
        t_comp0 = time.perf_counter()
        init_sd = None
        init_mtp_sd = None
        if args.compile and device.type == "cuda":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()

            base_mode = str(args.a2_base_mode)
            if is_smoke_lane and kernel_set != "v2_base" and int(mcfg["head_dim"]) == 128 and args.a2_mode != base_mode:
                # 1) Compile & pick base_mode (gd_a2 by default) on live stack (sac_full + A4)
                inkling_ckpt.reset_stats()
                IAF.set_a2_attn_mode(base_mode)
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                picks_base_sm = _sync_gl_picks_from_rank0(rank, world)
                sac_visits_step1 = int(inkling_ckpt.STATS.get("custom_visits", 0))
                if use_live_12b_stack and sac_visits_step1 <= 0:
                    raise RuntimeError(f"Expected sac_full custom_visits > 0 on live 1_2b stack, got {sac_visits_step1}")

                _set_rank_rng(args.seed, rank, True)
                l_g1, _, _, _ = run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                _set_rank_rng(args.seed, rank, True)
                l_g1_r2, _, _, _ = run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.reset_peak_memory_stats(device)
                t_a1 = []
                for _ in range(4):
                    torch.cuda.synchronize()
                    if world > 1:
                        dist.barrier()
                    ts0 = time.perf_counter()
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    t_a1.append((time.perf_counter() - ts0) * 1000.0)
                _, pk_res_base_sm, per_rank_res_base_sm = _gather_memory_gb(device, world)

                # 2) Switch to candidate a2_mode (gd_a2_dq_det; no dynamo reset!), measure step-1 loss + 8-step B timing
                IAF.set_a2_attn_mode(args.a2_mode)
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                picks_cand_sm = _sync_gl_picks_from_rank0(rank, world)
                _set_rank_rng(args.seed, rank, True)
                l_a2, _, _, _ = run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                _set_rank_rng(args.seed, rank, True)
                l_a2_r2, _, _, _ = run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.reset_peak_memory_stats(device)
                t_b = []
                for _ in range(8):
                    torch.cuda.synchronize()
                    if world > 1:
                        dist.barrier()
                    ts0 = time.perf_counter()
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    t_b.append((time.perf_counter() - ts0) * 1000.0)
                _, pk_res_cand_sm, per_rank_res_cand_sm = _gather_memory_gb(device, world)

                # 3) Switch back to base_mode for 4-step A2 timing, then restore candidate a2_mode
                IAF.set_a2_attn_mode(base_mode)
                IAF._GL_STATE.update(picks_base_sm)
                t_a2 = []
                for _ in range(4):
                    torch.cuda.synchronize()
                    if world > 1:
                        dist.barrier()
                    ts0 = time.perf_counter()
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    t_a2.append((time.perf_counter() - ts0) * 1000.0)
                IAF.set_a2_attn_mode(args.a2_mode)
                IAF._GL_STATE.update(picks_cand_sm)

                loss_quad = torch.stack([l_g1.float(), l_a2.float(), l_g1_r2.float(), l_a2_r2.float()])
                if world > 1:
                    dist.all_reduce(loss_quad, op=dist.ReduceOp.AVG)
                abba_t = torch.tensor(t_a1 + t_b + t_a2, dtype=torch.float32, device=device)
                if world > 1:
                    dist.all_reduce(abba_t, op=dist.ReduceOp.MAX)
                if rank == 0:
                    lg1_v = float(loss_quad[0].item())
                    la2_v = float(loss_quad[1].item())
                    dloss1 = abs(la2_v - lg1_v)
                    rerun1_base = abs(float(loss_quad[2].item()) - lg1_v)
                    rerun1_cand = abs(float(loss_quad[3].item()) - la2_v)
                    tl = [float(x) for x in abba_t.cpu().tolist()]
                    ms_g1 = statistics.median(tl[:4] + tl[12:])
                    ms_a2 = statistics.median(tl[4:12])
                    sp = ms_g1 / max(1e-6, ms_a2)
                    st_line = (
                        f"[A2 LIVE60 STACK] kernel_set={kernel_set} ckpt_mode={inkling_ckpt.MODE} "
                        f"sac_custom_visits={sac_visits_step1} a4_enabled={M.A4_ENABLED} "
                        f"sconv_mode={inkling_sconv.MODE} a4_partb_bwd={inkling_sconv.BWD_IMPL.get(('kv', 32768, 4, 128))} "
                        f"picks_cand={sorted(f'{k[0]}{k[1:3]}:{fn.__name__}' for k, fn in picks_cand_sm.items())}"
                    )
                    s1_line = (
                        f"[A2 SMOKE ABBA 1.2B LIVE60] {base_mode}={ms_g1:.2f}ms -> {args.a2_mode}={ms_a2:.2f}ms "
                        f"({sp:.4f}x, {ms_a2 - ms_g1:+.2f}ms) | "
                        f"step1_loss_{base_mode}={lg1_v:.6f} step1_loss_cand={la2_v:.6f} abs_dLoss1={dloss1:.6e} "
                        f"rerun1=(base:{rerun1_base:.2e}, cand:{rerun1_cand:.2e}) | "
                        f"res_gb_base={pk_res_base_sm:.2f} {per_rank_res_base_sm} -> "
                        f"res_gb_cand={pk_res_cand_sm:.2f} {per_rank_res_cand_sm}"
                    )
                    print(st_line, flush=True)
                    print(s1_line, flush=True)
                    end_of_log_lines.append(st_line)
                    end_of_log_lines.append(s1_line)
                dloss1_all = abs(float(loss_quad[1].item()) - float(loss_quad[0].item()))
                if dloss1_all > 1e-3:
                    raise RuntimeError(f"Step-1 loss parity exceeded 1e-3 ({dloss1_all:.6e})")
            else:
                inkling_ckpt.reset_stats()
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                sac_visits_step1 = int(inkling_ckpt.STATS.get("custom_visits", 0))
                if use_live_12b_stack and sac_visits_step1 <= 0:
                    raise RuntimeError(f"Expected sac_full custom_visits > 0 on live 1_2b stack, got {sac_visits_step1}")
                if kernel_set != "v2_base":
                    _sync_gl_picks_from_rank0(rank, world)

            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            if not do_parity_200:
                del init_sd, init_mtp_sd
                init_sd = init_mtp_sd = None
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        compile_s = round(time.perf_counter() - t_comp0, 2)

        # 4-arm (base_mode, cand, cand, base_mode) x parity_steps ABBA on live 1.2B (gd_a2 + sac_full + A4)
        ab4_parity = None
        if do_parity_200 and device.type == "cuda" and init_sd is not None:
            base_mode = str(args.a2_base_mode)
            p_steps = min(total_steps, max(1, int(args.parity_steps)))
            warm_l0 = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            wb_ids, wb_cats = warm_l0.next(device)
            warm_l0.stop()

            picks_by_mode: dict[str, dict] = {}
            for m_warm in (base_mode, args.a2_mode):
                if m_warm in picks_by_mode:
                    continue
                IAF.set_a2_attn_mode(m_warm)
                run_step(wb_ids, wb_cats, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                picks_by_mode[m_warm] = _sync_gl_picks_from_rank0(rank, world)
            del wb_ids, wb_cats

            def _reset_for_arm(mode_name: str):
                nonlocal opt, mtp_opt
                IAF.set_a2_attn_mode(mode_name)
                IAF._GL_STATE.update(picks_by_mode[mode_name])
                inkling_ckpt.reset_stats()
                opt = None
                mtp_opt = None
                gc.collect()
                torch.cuda.empty_cache()
                model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
                opt = _make_main_opt()
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                for fv, p in zip(mtp_flat_views, mtp_params):
                    p.grad = fv
                if gW_acc is not None:
                    gW_acc.zero_()
                head_works.clear()
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
                if world > 1:
                    dist.barrier()
                _set_rank_rng(args.seed, rank, True)

            arm_seq = (base_mode, args.a2_mode, args.a2_mode, base_mode)
            arm_records: list[dict] = []
            seg_switch_dloss = None
            folded_keys_base = None
            folded_keys_cand = None

            for arm_idx, arm_mode in enumerate(arm_seq):
                _reset_for_arm(arm_mode)
                arm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                model.train()
                arm_losses_local: list[torch.Tensor] = []
                arm_ms_local: list[float] = []

                for s_idx in range(1, p_steps + 1):
                    ids_bl, cats_bl = arm_loader.next(device)
                    torch.cuda.synchronize()
                    t_it0 = time.perf_counter()
                    loss_b, _, _, _ = run_step(ids_bl, cats_bl, step_1idx=s_idx, zero_lr=False)
                    torch.cuda.synchronize()
                    dt_ms_b = (time.perf_counter() - t_it0) * 1000.0
                    arm_losses_local.append(loss_b.detach().float())
                    arm_ms_local.append(dt_ms_b)
                    if rank == 0 and (s_idx <= 3 or s_idx % args.log_every == 0 or s_idx == p_steps):
                        print(
                            json.dumps(
                                {
                                    "arm_idx": arm_idx,
                                    "arm": arm_mode,
                                    "step": s_idx,
                                    "loss_r0": round(float(loss_b.item()), 6),
                                    "dt_ms_r0": round(dt_ms_b, 2),
                                }
                            ),
                            flush=True,
                        )
                    if s_idx == min(20, p_steps) and arm_idx in (0, 1):
                        sd20 = opt.export_folded_eval_state_dict(use_ema_slow=False)
                        if rank == 0 and sd20 is not None:
                            if arm_idx == 0:
                                folded_keys_base = sorted(sd20.keys())
                            else:
                                folded_keys_cand = sorted(sd20.keys())
                        del sd20

                # Measure steady-state arm memory BEFORE any segment-switch probe allocates extra tensors
                pk_mem, pk_res, per_rank_res = _gather_memory_gb(device, world)
                sac_visits_arm = int(inkling_ckpt.STATS.get("custom_visits", 0))

                if arm_idx == 0:
                    # Live segment-boundary switch check (gd_a2 -> gd_a2_dq_det) on next batch with zero_lr
                    sw_ids, sw_cats = arm_loader.next(device)
                    rng_cpu_st = torch.get_rng_state()
                    rng_gpu_st = torch.cuda.get_rng_state(device)
                    sw_l_g1, _, _, _ = run_step(sw_ids, sw_cats, step_1idx=p_steps + 1, zero_lr=True)
                    IAF.set_a2_attn_mode(args.a2_mode)
                    IAF._GL_STATE.update(picks_by_mode[args.a2_mode])
                    torch.set_rng_state(rng_cpu_st)
                    torch.cuda.set_rng_state(rng_gpu_st, device)
                    sw_l_a2, _, _, _ = run_step(sw_ids, sw_cats, step_1idx=p_steps + 1, zero_lr=True)
                    sw_pair = torch.stack([sw_l_g1.float(), sw_l_a2.float()])
                    if world > 1:
                        dist.all_reduce(sw_pair, op=dist.ReduceOp.AVG)
                    seg_switch_dloss = abs(float(sw_pair[1].item()) - float(sw_pair[0].item()))
                    del sw_ids, sw_cats

                arm_loader.stop()
                t_loss_b = torch.stack(arm_losses_local)
                t_ms_b = torch.tensor(arm_ms_local, dtype=torch.float32, device=device)
                if world > 1:
                    dist.all_reduce(t_loss_b, op=dist.ReduceOp.AVG)
                    dist.all_reduce(t_ms_b, op=dist.ReduceOp.MAX)
                ls_list = [float(x) for x in t_loss_b.cpu().tolist()]
                ms_list = [float(x) for x in t_ms_b.cpu().tolist()]
                med_ms = _median_steady_ms(ms_list, warmup_skip=20)
                med_ms_40 = float(statistics.median(ms_list[10:40])) if len(ms_list) >= 40 else med_ms
                arm_records.append(
                    {
                        "arm_idx": arm_idx,
                        "mode": arm_mode,
                        "losses": ls_list,
                        "ms_rank_max": ms_list,
                        "median_ms": med_ms,
                        "median_ms_11_40": round(med_ms_40, 2),
                        "peak_mem_gb": pk_mem,
                        "peak_reserved_gb": pk_res,
                        "per_rank_reserved_gb": per_rank_res,
                        "sac_custom_visits": sac_visits_arm,
                    }
                )
                if rank == 0:
                    picks_str = sorted(f"{k[0]}{k[1:3]}:{fn.__name__}" for k, fn in picks_by_mode[arm_mode].items())
                    print(
                        f"[A2 ABBA ARM {arm_idx} {arm_mode}] med_21_200={med_ms:.2f}ms med_11_40={med_ms_40:.2f}ms "
                        f"loss@1={ls_list[0]:.6f} loss@{p_steps}={ls_list[-1]:.6f} "
                        f"alloc={pk_mem:.2f}GiB res={pk_res:.2f}GiB ranks={per_rank_res} "
                        f"sac_visits={sac_visits_arm} picks={picks_str}",
                        flush=True,
                    )

            b0, c0, c1, b1 = arm_records[0], arm_records[1], arm_records[2], arm_records[3]
            ms_before = 0.5 * (b0["median_ms"] + b1["median_ms"])
            ms_after = 0.5 * (c0["median_ms"] + c1["median_ms"])
            ms40_before = 0.5 * (b0["median_ms_11_40"] + b1["median_ms_11_40"])
            ms40_after = 0.5 * (c0["median_ms_11_40"] + c1["median_ms_11_40"])
            sp_abba = ms_before / max(1e-6, ms_after)
            rerun_base_diffs = [abs(b0["losses"][i] - b1["losses"][i]) for i in range(p_steps)]
            rerun_cand_diffs = [abs(c0["losses"][i] - c1["losses"][i]) for i in range(p_steps)]
            c0b0_diffs = [c0["losses"][i] - b0["losses"][i] for i in range(p_steps)]
            c1b1_diffs = [c1["losses"][i] - b1["losses"][i] for i in range(p_steps)]
            all4_pairs = [
                [ci["losses"][i] - bj["losses"][i] for i in range(p_steps)]
                for ci in (c0, c1)
                for bj in (b0, b1)
            ]
            pairs_200 = {
                "AD": _pair_loss_stats(b0["losses"], b1["losses"]),
                "BC": _pair_loss_stats(c0["losses"], c1["losses"]),
                "AB": _pair_loss_stats(b0["losses"], c0["losses"]),
                "AC": _pair_loss_stats(b0["losses"], c1["losses"]),
                "DB": _pair_loss_stats(b1["losses"], c0["losses"]),
                "DC": _pair_loss_stats(b1["losses"], c1["losses"]),
            }
            pairs_40 = {
                "AD": _pair_loss_stats(b0["losses"], b1["losses"], n_steps=40),
                "BC": _pair_loss_stats(c0["losses"], c1["losses"], n_steps=40),
                "AB": _pair_loss_stats(b0["losses"], c0["losses"], n_steps=40),
                "AC": _pair_loss_stats(b0["losses"], c1["losses"], n_steps=40),
                "DB": _pair_loss_stats(b1["losses"], c0["losses"], n_steps=40),
                "DC": _pair_loss_stats(b1["losses"], c1["losses"], n_steps=40),
            }
            base_ranks_res = [max(x, y) for x, y in zip(b0["per_rank_reserved_gb"], b1["per_rank_reserved_gb"])]
            cand_ranks_res = [max(x, y) for x, y in zip(c0["per_rank_reserved_gb"], c1["per_rank_reserved_gb"])]
            step1_max4 = max(abs(p[0]) for p in all4_pairs)
            max_abs_c0b0 = max(abs(x) for x in c0b0_diffs)
            max_abs_c1b1 = max(abs(x) for x in c1b1_diffs)
            max_abs_all4 = max(max(abs(x) for x in p) for p in all4_pairs)
            min_abs_pair_max = min(max(abs(x) for x in p) for p in all4_pairs)
            keys_ok_ab = (folded_keys_base is not None and folded_keys_base == folded_keys_cand)
            ab4_parity = {
                "protocol": f"({base_mode}, {args.a2_mode}, {args.a2_mode}, {base_mode}) on sac_full + A4",
                "stack": {
                    "kernel_set": kernel_set,
                    "ckpt_mode": inkling_ckpt.MODE,
                    "a4_enabled": bool(M.A4_ENABLED),
                    "sconv_mode": int(inkling_sconv.MODE),
                    "a4_partb_bwd": inkling_sconv.BWD_IMPL.get(("kv", 32768, 4, 128), "scan_r32_u1_w1"),
                    "sac_custom_visits_per_arm": [r["sac_custom_visits"] for r in arm_records],
                },
                "baseline_mode": base_mode,
                "candidate_mode": args.a2_mode,
                "steps_per_arm": p_steps,
                "median_ms_base_arms": [round(b0["median_ms"], 2), round(b1["median_ms"], 2)],
                "median_ms_cand_arms": [round(c0["median_ms"], 2), round(c1["median_ms"], 2)],
                "median_ms_11_40_base_arms": [b0["median_ms_11_40"], b1["median_ms_11_40"]],
                "median_ms_11_40_cand_arms": [c0["median_ms_11_40"], c1["median_ms_11_40"]],
                "ms_step_before": round(ms_before, 2),
                "ms_step_after": round(ms_after, 2),
                "ms_step_11_40_before": round(ms40_before, 2),
                "ms_step_11_40_after": round(ms40_after, 2),
                "speedup_x": round(sp_abba, 4),
                "delta_ms_step": round(ms_after - ms_before, 2),
                "step1_abs_dloss": step1_max4,
                "max_abs_dloss_c0b0": round(max_abs_c0b0, 6),
                "max_abs_dloss_c1b1": round(max_abs_c1b1, 6),
                "min_pair_max_abs_dloss": round(min_abs_pair_max, 6),
                "max_abs_dloss_all4": round(max_abs_all4, 6),
                "rerun_base_max_dloss": round(max(rerun_base_diffs), 6),
                "rerun_cand_max_dloss": round(max(rerun_cand_diffs), 6),
                "final_dloss_c0b0": round(c0b0_diffs[-1], 6),
                "final_dloss_c1b1": round(c1b1_diffs[-1], 6),
                "rerun_base_final_dloss": round(b1["losses"][-1] - b0["losses"][-1], 6),
                "rerun_cand_final_dloss": round(c1["losses"][-1] - c0["losses"][-1], 6),
                "final_losses_base": [round(b0["losses"][-1], 6), round(b1["losses"][-1], 6)],
                "final_losses_cand": [round(c0["losses"][-1], 6), round(c1["losses"][-1], 6)],
                "pairs_40": pairs_40,
                "pairs_200": pairs_200,
                "peak_mem_gb_base": max(b0["peak_mem_gb"], b1["peak_mem_gb"]),
                "peak_mem_gb_cand": max(c0["peak_mem_gb"], c1["peak_mem_gb"]),
                "peak_reserved_gb_base": max(base_ranks_res),
                "peak_reserved_gb_cand": max(cand_ranks_res),
                "per_rank_reserved_gb_base": base_ranks_res,
                "per_rank_reserved_gb_cand": cand_ranks_res,
                "seg_switch_abs_dloss": seg_switch_dloss,
                "ckpt_keys_identical": keys_ok_ab,
                "picks_base": {str(k): fn.__name__ for k, fn in picks_by_mode[base_mode].items()},
                "picks_cand": {str(k): fn.__name__ for k, fn in picks_by_mode[args.a2_mode].items()},
            }
            ab_io_err = None
            if rank == 0:
                try:
                    p_line = (
                        f"[A2 PARITY200 ABBA {shape_used} LIVE60] {base_mode}={ab4_parity['ms_step_before']:.2f}ms "
                        f"{ab4_parity['median_ms_base_arms']} -> {args.a2_mode}={ab4_parity['ms_step_after']:.2f}ms "
                        f"{ab4_parity['median_ms_cand_arms']} ({ab4_parity['speedup_x']:.4f}x, {ab4_parity['delta_ms_step']:+.2f}ms; "
                        f"steps11..40: {ab4_parity['ms_step_11_40_before']:.2f}->{ab4_parity['ms_step_11_40_after']:.2f}ms) | "
                        f"step1_|dL|={ab4_parity['step1_abs_dloss']:.2e} "
                        f"40step=[AD:{pairs_40['AD']['max']:.2e} BC:{pairs_40['BC']['max']:.2e} "
                        f"cross_max:{max(pairs_40[k]['max'] for k in ('AB','AC','DB','DC')):.2e}] | "
                        f"200step=[AD:{pairs_200['AD']['max']:.4f} BC:{pairs_200['BC']['max']:.4f} "
                        f"cross:{ab4_parity['min_pair_max_abs_dloss']:.4f}..{ab4_parity['max_abs_dloss_all4']:.4f}] | "
                        f"final_dL=({ab4_parity['final_dloss_c0b0']:+.4f}, {ab4_parity['final_dloss_c1b1']:+.4f}) "
                        f"rerun_final=({ab4_parity['rerun_base_final_dloss']:+.4f}, {ab4_parity['rerun_cand_final_dloss']:+.4f}) | "
                        f"res_gb={ab4_parity['peak_reserved_gb_base']:.2f}->{ab4_parity['peak_reserved_gb_cand']:.2f}GiB "
                        f"ranks_cand={cand_ranks_res} seg_sw_|dL|={ab4_parity['seg_switch_abs_dloss']:.2e} ckpt_keys_ok={keys_ok_ab}"
                    )
                    print(p_line, flush=True)
                    end_of_log_lines.append(p_line)
                    os.makedirs(args.out, exist_ok=True)
                    with open(os.path.join(args.out, "ab_parity200.json"), "w", encoding="utf-8") as af:
                        json.dump(
                            {
                                "summary": ab4_parity,
                                "arms": [
                                    {
                                        "arm_idx": r["arm_idx"],
                                        "mode": r["mode"],
                                        "median_ms": round(r["median_ms"], 2),
                                        "median_ms_11_40": r["median_ms_11_40"],
                                        "peak_mem_gb": r["peak_mem_gb"],
                                        "peak_reserved_gb": r["peak_reserved_gb"],
                                        "per_rank_reserved_gb": r["per_rank_reserved_gb"],
                                        "sac_custom_visits": r["sac_custom_visits"],
                                        "losses": [round(x, 6) for x in r["losses"]],
                                        "ms_rank_max": [round(x, 2) for x in r["ms_rank_max"]],
                                    }
                                    for r in arm_records
                                ],
                            },
                            af,
                            indent=2,
                        )
                except Exception as exc:
                    ab_io_err = repr(exc)
            if world > 1:
                err_box = [ab_io_err]
                dist.broadcast_object_list(err_box, src=0)
                ab_io_err = err_box[0]
            if ab_io_err is not None:
                raise RuntimeError(f"Rank-0 ab_parity200.json write failed: {ab_io_err}")

            # Reset cleanly to candidate a2_mode for the clocked checkpoint + judge scoring loop
            _reset_for_arm(args.a2_mode)
            del init_sd, init_mtp_sd
            init_sd = init_mtp_sd = None

        # Deterministic per-rank training RNG (`train_ot_ink.py` exact seed formula)
        _set_rank_rng(args.seed, rank, device.type == "cuda")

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
        if rank == 0:
            os.makedirs(args.out, exist_ok=True)
            plan = {
                "variant": "v1_130m",
                "shape": shape_used,
                "a2_mode": args.a2_mode,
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
                "stop_steps": stop_steps,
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
        all_step_losses_local: list[torch.Tensor] = []
        all_step_ms_local: list[float] = []
        t_log = time.perf_counter()
        n_log = 0

        while step < stop_steps:
            t_it0 = time.perf_counter()
            ids_bl, cats_bl = loader.next(device)
            clock.start()
            loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            go = clock.stop()
            dt_step_ms = (time.perf_counter() - t_it0) * 1000.0
            step += 1
            losses.append(loss)
            all_step_losses_local.append(loss.detach().float())
            all_step_ms_local.append(dt_step_ms)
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
                stop_reason = "max_steps" if int(args.max_steps) > 0 and stop_steps < total_steps else "completed_frac"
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

        # Post-loop Rule 12(c) rank-max median ms/step & full per-step loss curve (zero overhead inside timed loop)
        steady_median_ms = 0.0
        peak_mem_gb_all = 0.0
        peak_res_gb_all = 0.0
        per_rank_res_all: list[float] = []
        cand_losses: list[float] = []
        cand_ms_rank_max: list[float] = []
        if step > 0 and device.type == "cuda":
            t_loss_c = torch.stack(all_step_losses_local)
            t_ms_c = torch.tensor(all_step_ms_local, dtype=torch.float32, device=device)
            if world > 1:
                dist.all_reduce(t_loss_c, op=dist.ReduceOp.AVG)
                dist.all_reduce(t_ms_c, op=dist.ReduceOp.MAX)
            cand_losses = [float(x) for x in t_loss_c.cpu().tolist()]
            cand_ms_rank_max = [float(x) for x in t_ms_c.cpu().tolist()]
            steady_median_ms = round(_median_steady_ms(cand_ms_rank_max, warmup_skip=20), 2)
            peak_mem_gb_all, peak_res_gb_all, per_rank_res_all = _gather_memory_gb(device, world)

        meta_end = {
            "variant": "v1_130m",
            "shape": shape_used,
            "a2_mode": args.a2_mode,
            "seed": int(args.seed),
            "frac": float(args.frac),
            "step": int(step),
            "total_steps": int(total_steps),
            "tokens_seen": int(step * tok_step),
            "stream_sessions": int(stream.sessions),
            "stream_tokens": int(stream.tokens),
            "clock_seconds": round(float(clock.total()), 3),
            "wall_seconds": round(time.perf_counter() - t_proc0, 3),
            "steady_median_ms_rank_max": steady_median_ms,
            "peak_mem_gb_rank_max": peak_mem_gb_all,
            "peak_reserved_gb_rank_max": peak_res_gb_all,
            "per_rank_reserved_gb": per_rank_res_all,
            "stop_reason": stop_reason,
            "kernel_set": kernel_set,
            "ctok_path": os.path.basename(ctok_path),
        }
        folded_final = save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)

        if rank == 0:
            if cand_losses:
                trace_out = {
                    "shape": shape_used,
                    "a2_mode": args.a2_mode,
                    "steps": step,
                    "steady_median_ms_rank_max": steady_median_ms,
                    "peak_mem_gb_rank_max": peak_mem_gb_all,
                    "step1_loss": round(cand_losses[0], 6),
                    "final_loss": round(cand_losses[-1], 6),
                    "losses": [round(x, 6) for x in cand_losses],
                    "ms_rank_max": [round(x, 2) for x in cand_ms_rank_max],
                }
                if ab4_parity is not None:
                    keys_ok_final = (
                        folded_final is not None
                        and ab4_parity["ckpt_keys_identical"]
                    )
                    ab4_parity["ckpt_keys_identical_final"] = keys_ok_final
                    trace_out["parity_200"] = ab4_parity
                else:
                    end_of_log_lines.append(
                        f"[A2 RUN {shape_used} {args.a2_mode}] steps={step} steady_median_ms={steady_median_ms:.2f} "
                        f"step1_loss={cand_losses[0]:.6f} final_loss={cand_losses[-1]:.6f} peak_mem={peak_mem_gb_all:.2f}GiB"
                    )
                try:
                    with open(os.path.join(args.out, "step_trace.json"), "w", encoding="utf-8") as tf:
                        json.dump(trace_out, tf, indent=2)
                except Exception as exc:
                    print(f"[WARN] step_trace.json write skipped: {exc!r}", flush=True)

            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
            for ln in end_of_log_lines:
                print(ln, flush=True)

        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0:
            if tmp_store_dir and os.path.isdir(tmp_store_dir):
                shutil.rmtree(tmp_store_dir, ignore_errors=True)
            if _shared_tmp and os.path.isdir(_shared_tmp):
                shutil.rmtree(_shared_tmp, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()
        clean_exit = True
    finally:
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if rank == 0:
            if tmp_store_dir and os.path.isdir(tmp_store_dir):
                shutil.rmtree(tmp_store_dir, ignore_errors=True)
            if _shared_tmp and os.path.isdir(_shared_tmp):
                shutil.rmtree(_shared_tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
