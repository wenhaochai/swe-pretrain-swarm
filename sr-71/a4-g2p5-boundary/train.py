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

_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_jit_root = f"/tmp/nanotb_jit_{os.getuid()}_r{_local_rank_env}"
os.environ.setdefault("TRITON_CACHE_DIR", f"{_jit_root}/triton")
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"{_jit_root}/inductor")
os.environ.setdefault("TORCH_EXTENSIONS_DIR", f"{_jit_root}/torch_ext")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
import json
import math
import queue
import shutil
import sys
import threading
import time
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
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import ladder_bench as LB  # sr-71: per-GPU ladder-shape bench after the checkpoint
import kprof as KP  # sr-71 group D: per-step GPU timing + one kernel/aten-glue profile, printed last
KP.TITLE = "[A4 Part A] v1_130m + G1 + G2 phase 5 (sr-71: phase 4 + block-boundary attention post sconv*scale in one kernel, phase-3 bwd) + G5 + G8: 130M stock ref 1-200 + parity, ABC-CBA (g2,g8) = (6,1)/(5,1)/(0,0), then a rule-12 ladder bench of g2 = 0/2/3/4/5/6"
KP.GLUE = "ML"
# sr-71 profile run: keep the FRAC=0.1 data and schedule (total_steps) but stop the loop after V2_MAX_STEPS steps.
MAX_STEPS = int(os.environ.get("V2_MAX_STEPS", "520"))
PROF_STEP = 30       # the one profiled step (top g2 mode + g8=1, the stack)
REF_STEPS = 200      # in-run stock reference: steps 1-200 with g2=0, then restore the exact post-warmup state
ABBA_FROM, ABBA_BLOCK = 200, 40
# (g2, g8) per 40-step block, repeated: A = G2 phase 5 (+G8), B = G2 phase 4 (+G8), C = stock post-sublayer path
ABBA_MODES = ((6, 1), (5, 1), (0, 0), (0, 0), (5, 1), (6, 1))
G2_FAILED = []
G2K_FAILED = []
G2B_FAILED = []
G2C_FAILED = []
G2D_FAILED = []
G2E_FAILED = []
G8_FAILED = []


def _g2_top():
    if G2_FAILED or G2K_FAILED or G2B_FAILED or G2C_FAILED:
        return 0 if G2_FAILED else (1 if G2K_FAILED else (2 if G2B_FAILED else 3))
    # phase 5 = phase 4 + the block-boundary attention post kernel (its backward is the phase-3 scan)
    return 4 if G2D_FAILED else (5 if G2E_FAILED else 6)


def _set_g2(mode):
    M.G2_EPILOGUE = mode >= 1
    M.G2_KERNEL = mode >= 2
    M.G2_BWD2 = min(3, max(0, mode - 2))
    M.G2_BOUNDARY = mode >= 6


def _set_g8(on):
    M.G8_ACCUM = bool(on) and not G8_FAILED


def _g8_grad_check(model, ids_bl, eos_id, device):
    """sr-71 G8: the same forward/backward with G8 off, off again (determinism control) and on; every param grad
    compared bitwise. The emb-dropout RNG is replayed so the three passes see the same graph."""
    ids_2d = ids_bl[:1]
    cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
    ids_1d = ids_2d.reshape(-1)
    params = [p for p in model.parameters() if p.requires_grad]
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    rng = torch.cuda.get_rng_state(device)
    g_cot = torch.Generator(device=device).manual_seed(4242)
    cot = None
    outs = []
    for on in (False, False, True):
        _set_g8(on)
        torch.cuda.set_rng_state(rng, device)
        h = model.hidden(ids_1d, cu, mx)
        if cot is None:
            cot = torch.randn(h.shape, generator=g_cot, device=device, dtype=torch.float32)
        loss = (h.float() * cot).sum()
        gs = torch.autograd.grad(loss, params, allow_unused=True)
        outs.append([None if g is None else g.detach().clone() for g in gs])
        del h, loss, gs
    _set_g8(True)

    def cmp(a, b):
        nbad, worst, wname = 0, 0.0, ""
        for n, x, y in zip(names, a, b):
            if x is None and y is None:
                continue
            if x is None or y is None or not torch.equal(x, y):
                nbad += 1
                d = float("inf") if (x is None or y is None) else ((x.float() - y.float()).abs().max() / x.float().abs().max().clamp_min(1e-30)).item()
                if d > worst:
                    worst, wname = d, n
        return nbad, worst, wname

    n0, w0, m0 = cmp(outs[0], outs[1])
    n1, w1, m1 = cmp(outs[0], outs[2])
    return (f"[g8check] {len(params)} param grads: off vs off {n0} differ (max rel {w0:.2e} {m0}); "
            f"off vs on {n1} differ (max rel {w1:.2e} {m1}) -> {'BIT-EXACT' if n1 == 0 else ('within noise' if n0 > 0 else 'MISMATCH')}")
KP._ROWS = 34
KP.GLUE_ROWS = 16
LOSS_TRACE = 200   # rule 12(b): parity over 200 steps vs the in-run stock reference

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

        kernel_set = M.configure_kernel_set(args.kernel_set, size="130m")
        OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = (kernel_set == "gd_joint_opt")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sconv_bwd_choice = {}
        if device.type == "cuda":
            if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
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
                # sr-71 G2 phase 2: config of the fused sconv_res backward for C = hidden (rank 0 picks, all agree)
                obj = [None, []]
                if rank == 0:
                    try:
                        obj = list(inkling_static_sconv.select_res_bwd_impl(device, [int(args.hidden)], N=N_micro, iters=20))
                    except Exception as e:
                        obj = [{}, [f"[res_bwd] select raised {type(e).__name__}: {str(e)[:200]}"]]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                inkling_static_sconv.RES_BWD_IMPL.clear()
                inkling_static_sconv.RES_BWD_IMPL.update(obj[0] or {})
                if int(args.hidden) not in inkling_static_sconv.RES_BWD_IMPL:
                    G2B_FAILED.append("no res_bwd config passed the check")
                if rank == 0:
                    for line in obj[1]:
                        KP.note(line)
                # sr-71 G2 phase 3: config of the y-recomputing backward (bitwise vs phase 2 with the same config)
                obj = [None, []]
                if rank == 0:
                    try:
                        obj = list(inkling_static_sconv.select_res3_bwd_impl(device, [int(args.hidden)], N=N_micro, iters=20))
                    except Exception as e:
                        obj = [{}, [f"[res3_bwd] select raised {type(e).__name__}: {str(e)[:200]}"]]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                inkling_static_sconv.RES3_BWD_IMPL.clear()
                inkling_static_sconv.RES3_BWD_IMPL.update(obj[0] or {})
                if int(args.hidden) not in inkling_static_sconv.RES3_BWD_IMPL:
                    G2C_FAILED.append("no res3_bwd config passed the bitwise check")
                if rank == 0:
                    for line in obj[1]:
                        KP.note(line)
                # sr-71 G2 phase 4: the picked phase-3 config also writing d_res (bitwise vs phase 3 + the cast)
                obj = [[], []]
                if rank == 0 and not G2C_FAILED:
                    try:
                        obj = list(inkling_static_sconv.check_res4_bwd(device, [int(args.hidden)], N=N_micro))
                    except Exception as e:
                        obj = [[], [f"[res4_bwd] check raised {type(e).__name__}: {str(e)[:200]}"]]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if int(args.hidden) not in (obj[0] or []):
                    G2D_FAILED.append("res4_bwd bitwise check did not pass")
                if rank == 0:
                    for line in obj[1]:
                        KP.note(line)
                # sr-71 G2 phase 5: sconv*scale forward bitwise vs stock, backward bitwise vs the phase-3 op
                obj = [[], []]
                if rank == 0 and not G2C_FAILED and not G2D_FAILED:
                    try:
                        obj = list(inkling_static_sconv.check_scale3(device, [int(args.hidden)], N=N_micro))
                    except Exception as e:
                        obj = [[], [f"[scale3] check raised {type(e).__name__}: {str(e)[:200]}"]]
                if world > 1:
                    dist.broadcast_object_list(obj, src=0)
                if int(args.hidden) not in (obj[0] or []):
                    G2E_FAILED.append("scale3 bitwise check did not pass")
                if rank == 0:
                    for line in obj[1]:
                        KP.note(line)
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

        # Untimed Triton/Inductor compile warmup (`lr=0`), restoring exact initial weights before `clock.init()`
        t_comp0 = time.perf_counter()
        if args.compile and device.type == "cuda":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            warm_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            b_ids, b_cats = warm_loader.next(device)
            warm_loader.stop()
            # sr-71 G2 phase 1: on-device check of the fused op vs the stock formula (bit-exact expected), every rank
            try:
                import inkling_static_sconv as _SS
                g_ck = torch.Generator(device="cpu").manual_seed(777)
                n_ck, c_ck = 8192, mcfg["hidden"]
                x_ck = torch.randn(n_ck, c_ck, generator=g_ck).to(device, torch.bfloat16)
                w_ck = (torch.randn(4, 1, c_ck, generator=g_ck) * 0.3).to(device)
                seg_ck = torch.cumsum((torch.rand(n_ck, generator=g_ck) < 1.0 / 512).long(), 0).to(device)
                same_ck = [(seg_ck[k:] == seg_ck[:-k]).float().unsqueeze(-1) for k in (1, 2, 3)]
                sc_ck = (1 + 0.1 * torch.randn(c_ck, generator=g_ck)).to(device)
                for ob, rdt in ((False, torch.bfloat16), (True, torch.float32)):
                    r_ck = torch.randn(n_ck, c_ck, generator=g_ck).to(device, rdt)
                    ref_ck = r_ck.float() + _SS.static_sconv(x_ck, w_ck, *same_ck).float() * sc_ck
                    ref_ck = ref_ck.to(torch.bfloat16) if ob else ref_ck
                    o_ck = _SS.static_sconv_res(x_ck, w_ck, *same_ck, sc_ck, r_ck, ob)
                    nbad = int((o_ck != ref_ck).sum().item())
                    KP.note(f"[g2k] device check out_bf16={ob}: {nbad}/{o_ck.numel()} elems differ from stock, "
                            f"max|d|={(o_ck.float() - ref_ck.float()).abs().max().item():.3e}")
                del x_ck, r_ck, ref_ck, o_ck
            except Exception as e:
                G2K_FAILED.append(f"check {type(e).__name__}: {str(e)[:300]}")
            # compile every G2 path before clock.init: stock, phase 0, phase 1 (failures fall back deterministically)
            _set_g2(0)
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            _set_g2(1)
            try:
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
            except Exception as e:   # deterministic on every rank (compile/shape error): fall back to the stock path
                G2_FAILED.append(f"{type(e).__name__}: {str(e)[:300]}")
                KP.note(f"[g2] warmup failed, stock path only: {G2_FAILED[0]}")
            if not G2_FAILED and not G2K_FAILED:
                _set_g2(2)
                try:
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                except Exception as e:
                    G2K_FAILED.append(f"warmup {type(e).__name__}: {str(e)[:300]}")
            if not G2_FAILED and not G2K_FAILED and not G2B_FAILED:
                _set_g2(3)
                try:
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                except Exception as e:
                    G2B_FAILED.append(f"warmup {type(e).__name__}: {str(e)[:300]}")
            if not G2_FAILED and not G2K_FAILED and not G2B_FAILED and not G2C_FAILED:
                _set_g2(4)
                try:
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                except Exception as e:
                    G2C_FAILED.append(f"warmup {type(e).__name__}: {str(e)[:300]}")
            if not G2_FAILED and not G2K_FAILED and not G2B_FAILED and not G2C_FAILED and not G2D_FAILED:
                _set_g2(5)
                try:
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                except Exception as e:
                    G2D_FAILED.append(f"warmup {type(e).__name__}: {str(e)[:300]}")
            if _g2_top() == 6:
                _set_g2(6)
                try:
                    run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                except Exception as e:
                    G2E_FAILED.append(f"warmup {type(e).__name__}: {str(e)[:300]}")
            if G2K_FAILED:
                KP.note(f"[g2k] phase 1 disabled: {G2K_FAILED[0]}")
            if G2B_FAILED:
                KP.note(f"[g2b] phase 2 disabled: {G2B_FAILED[0]}")
            if G2C_FAILED:
                KP.note(f"[g2c] phase 3 disabled: {G2C_FAILED[0]}")
            if G2D_FAILED:
                KP.note(f"[g2d] phase 4 disabled: {G2D_FAILED[0]}")
            if G2E_FAILED:
                KP.note(f"[g2e] phase 5 disabled: {G2E_FAILED[0]}")
            # sr-71 G8: compile the ACC kernel variants (g2 at its top mode), then the bitwise grad check
            _set_g2(_g2_top())
            _set_g8(True)
            try:
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True)
                msg = _g8_grad_check(model, b_ids, eos_id, device)
                if "MISMATCH" in msg:
                    G8_FAILED.append(msg)
                KP.note(msg)
            except Exception as e:
                G8_FAILED.append(f"{type(e).__name__}: {str(e)[:300]}")
                KP.note(f"[g8] disabled: {G8_FAILED[0]}")
            _set_g8(False)
            _set_g2(0)
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
        compile_s = round(time.perf_counter() - t_comp0, 2)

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

        # sr-71: in-run stock reference (g2=0) for steps 1-REF_STEPS, then restore the same state the warmup restored
        ref_trace = []
        if REF_STEPS > 0 and not is_smoke_lane and not G2_FAILED and device.type == "cuda":
            init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
            model.train()
            _set_g2(0)
            for r_step in range(REF_STEPS):
                ids_bl, cats_bl = loader.next(device)
                kp_key = "ref warmup(1-20)" if r_step < 20 else "ML ref g2=0"
                with KP.step(kp_key, "ML" if r_step + 1 == PROF_STEP else None, rank):
                    loss, _, _, _ = run_step(ids_bl, cats_bl, step_1idx=r_step + 1, zero_lr=False)
                ref_trace.append(loss.detach().float().reshape(1))
            loader.stop()
            loader = None
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            torch.manual_seed(133700 + args.seed * 100 + rank)
            np.random.seed(133700 + args.seed * 100 + rank)
            torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
            torch.cuda.reset_peak_memory_stats(device)

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0

        loss_trace = []
        ids_bl = None
        while step < min(total_steps, MAX_STEPS):
            ids_bl, cats_bl = loader.next(device)
            clock.start()
            g2_top = _g2_top()
            g2_mode = g2_top
            g8_mode = 0 if G8_FAILED else 1
            if step >= ABBA_FROM:
                m2, m8 = ABBA_MODES[((step - ABBA_FROM) // ABBA_BLOCK) % len(ABBA_MODES)]
                g2_mode, g8_mode = min(g2_top, m2), min(g8_mode, m8)
            _set_g2(g2_mode)
            _set_g8(g8_mode)
            if step < 20:
                kp_key = "warmup(1-20)"
            elif step < ABBA_FROM:
                kp_key = f"ML stack g2={g2_mode} g8={g8_mode}"
            else:
                kp_key = f"ML abba g2={g2_mode} g8={g8_mode}"
            prof = "ML" if step + 1 == PROF_STEP else None
            with KP.step(kp_key, prof, rank):
                loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=step + 1, zero_lr=False)
            go = clock.stop()
            if step < LOSS_TRACE:
                loss_trace.append(loss.detach().float().reshape(1))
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
            if step >= MAX_STEPS:
                stop_reason = "max_steps_profile"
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
        if rank == 0 and loss_trace:
            try:
                lt = torch.cat(loss_trace).cpu().tolist()
                KP.note(f"[loss_trace] rank-0 loss steps 1-3: " + " ".join(f"{v:.6f}" for v in lt[:3]))
                if ref_trace:
                    rt = torch.cat(ref_trace).cpu().tolist()
                    KP.note(f"[ref_trace] rank-0 stock loss steps 1-3: " + " ".join(f"{v:.6f}" for v in rt[:3]))
                    n = min(len(rt), len(lt))
                    d = [abs(a - b) for a, b in zip(lt[:n], rt[:n])]
                    # compact (the judge keeps a ~13 KB log tail): max |dL| and the last loss per 25-step block
                    KP.note("[parity_trace] per 25 steps max|dL| / main L / ref L: " + " ".join(
                        f"{i0 + 1}-{min(n, i0 + 25)}:{max(d[i0:i0 + 25]):.4f}/{lt[min(n, i0 + 25) - 1]:.3f}/{rt[min(n, i0 + 25) - 1]:.3f}"
                        for i0 in range(0, n, 25)))
                    KP.note(f"[parity] g2={_g2_top()} g8={0 if G8_FAILED else 1} vs in-run stock over {n} steps: step1 |dL|={d[0]:.3e} (<=1e-4) "
                            f"max |dL|={max(d):.4f} @step {d.index(max(d)) + 1} (<=0.14) final |dL|={d[-1]:.4f} (<=0.01) "
                            f"mean |dL|={sum(d) / n:.4f} -> {'PASS' if d[0] <= 1e-4 and max(d) <= 0.14 and d[-1] <= 0.01 else 'FAIL'}")
                KP.note(f"[plan] total_steps={total_steps} warmup_steps={warmup_steps} ran={step} stop={stop_reason} "
                        f"sconv_bwd={sconv_bwd_choice} kernel_set={kernel_set} "
                        f"peak_mem={torch.cuda.max_memory_allocated(device) / 2 ** 30 if device.type == 'cuda' else 0.0:.2f}GiB")
            except Exception as e:
                print(f"[loss_trace] failed: {e}", flush=True)
        save_submission_checkpoint(args.out, rank, world, opt, mcfg, meta_end)
        if device.type == "cuda" and ids_bl is not None and os.environ.get("NANOTB_SMOKE") != "1":
            def _bench_mode(g2, g8):
                _set_g2(g2)
                M.G8_ACCUM = bool(g8)
            LB.run(M, args, ctok, build_model_config, surf_rows_all, ids_bl, eos_id, device, rank, world, _bench_mode, KP.note)
        if rank == 0:
            print("TRAIN_DONE", json.dumps(meta_end), flush=True)
            KP.report()
    finally:
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
        if use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
