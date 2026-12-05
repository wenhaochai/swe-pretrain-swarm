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
A7_PARITY_STEPS = int(os.environ.get("A7_PARITY_STEPS", "0"))
A7_ABBA_BLOCKS = int(os.environ.get("A7_ABBA_BLOCKS", "0"))
A7_MICROBENCH = int(os.environ.get("A7_MICROBENCH", "1"))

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
import mtp_kernels as MK
import optim_zero1 as OZ
import test_a7_part3_fp32 as T_A7P3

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
    ap.add_argument("--ce_chunk", type=int, default=65536)
    ap.add_argument("--mtp_cap", type=int, default=3072)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument(
        "--kernel_set",
        default="auto",
        choices=["auto", "gd_joint_opt", "v2_base"],
        help="Kernel set switch: 'auto' uses M.SIZE_KERNEL_SET['130m'] (default 'gd_joint_opt'); 'v2_base' selects legacy set.",
    )
    ap.add_argument("--a7_parity_steps", type=int, default=A7_PARITY_STEPS)
    ap.add_argument("--a7_abba_blocks", type=int, default=A7_ABBA_BLOCKS)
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
        self._use_fused = True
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
        if getattr(self, "_use_fused", True) and h_sel.is_cuda and h_sel.dtype in (torch.bfloat16, torch.float32):
            return MK.horizon_head_forward(self, h_sel, *e_toks)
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
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            else:
                inkling_static_sconv.BWD_IMPL.clear()
        if args.compile and device.type == "cuda":
            M.compile_blocks()
            OZ.compile_optim_helpers()
        if device.type == "cuda":
            MK.get_mtp_kernels()
            if rank == 0:
                import test_a7_fp32 as T_A7P1
                with torch.random.fork_rng(devices=[device]):
                    T_A7P1.test_part1_head_and_mtp(device)
                    T_A7P1.test_part2_and_part3_interfaces(device)
                    T_A7P3.run_all_a7_part3_tests(device=device, verbose=True)
                    if A7_MICROBENCH:
                        T_A7P3.bench_a7_part3_subsystems(device=device)
            if world > 1:
                dist.barrier()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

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
        fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
        mtp_ws = CK.DenseBF16CEWorkspace(
            chunk=2 * mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"],
            device=device, world=1, alloc_wgrad=False, alloc_z_cat=True,
        )
        mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

        ce_chunk_eff = min(int(args.ce_chunk), N_micro)
        ce_ws = CK.DenseBF16CEWorkspace(
            chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
            surf_rows=model.head_surface_rows,
        )
        ce_ws_ref = (
            CK.DenseBF16CEWorkspace(
                chunk=min(16384, N_micro), vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            if (args.a7_parity_steps > 0 or args.a7_abba_blocks > 0)
            else None
        )
        gW_acc = (
            torch.zeros_like(ce_ws.gW_fp32_pad)
            if (n_micro > 1 and (args.a7_parity_steps > 0 or args.a7_abba_blocks > 0 or device.type != "cuda"))
            else None
        )
        args_stats_out = [
            torch.zeros((), dtype=torch.float32, device=device),
            torch.zeros((), dtype=torch.float32, device=device),
        ]
        head_works: list = []

        # Exact frozen v1 9-category loss weights (`all_manifest.json` `adapted_weights`)
        w_tc_shell = 0.36
        w_reply = 0.28
        anneal_min = 0.15
        w_dead_np = np.array([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        w_ctx_np = np.array([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=np.float32)
        w_src_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=np.float32)
        w_synth_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        w_copy_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        w_dead_lut = torch.from_numpy(w_dead_np).to(device=device)
        w_ctx_lut = torch.from_numpy(w_ctx_np).to(device=device)
        w_src_lut = torch.from_numpy(w_src_np).to(device=device)
        w_synth_lut = torch.from_numpy(w_synth_np).to(device=device)
        w_copy_lut = torch.from_numpy(w_copy_np).to(device=device)
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
        phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
        has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)
        mtp_prep_ws = MK.StepMTPPrepWorkspace(
            n_micro=n_micro,
            micro=micro,
            seq_len=T,
            mtp_cap_micro=mtp_cap_micro,
            phi_arr_or_gpu=phi_lut_gpu,
            conj_cat_lut=conj_cat_lut,
            mtp_cat_lut=mtp_cat_lut,
            eos_id=eos_id,
            device=device,
        )

        def run_step(
            ids_bl: torch.Tensor,
            cats_bl: torch.Tensor,
            step_1idx: int,
            zero_lr: bool = False,
            use_a7_p3: bool = True,
        ):
            a7_on = bool(use_a7_p3 and mtp_prep_ws is not None and fused_mtp_opt is not None)
            mtp_mod.head2._use_fused = a7_on
            mtp_mod.head3._use_fused = a7_on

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
            mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)

            if a7_on:
                w_lut_9_np = (
                    np.float32(af_dead) * w_dead_np
                    + np.float32(af_cur) * w_ctx_np
                    + np.float32(af_src) * w_src_np
                    + np.float32(w6_cur) * w_synth_np
                    + np.float32(w7_cur) * w_copy_np
                )
                micro_inputs, w_stats = mtp_prep_ws.run_prep(
                    ids_bl,
                    cats_bl,
                    w_lut_9_np.tolist(),
                    beta_conj_cur,
                    lam2_cur,
                    lam3_cur,
                    M.doc_boundaries,
                )
            else:
                w_lut_cur = (
                    af_dead * w_dead_lut
                    + af_cur * w_ctx_lut
                    + af_src * w_src_lut
                    + w6_cur * w_synth_lut
                    + w7_cur * w_copy_lut
                )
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

                    micro_inputs.append(
                        (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, None, idx3, w3_sel, None, None)
                    )
                w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])

            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

            opt.zero_grads()
            mtp_flat_buf.zero_()
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    p.grad = fv
            head_works.clear()

            W_det = opt.head_act.detach() if mtp_active else None
            if a7_on:
                ce_ws.reset_step_stats()
                emb_det = None
            else:
                if gW_acc is not None:
                    gW_acc.zero_()
                loss_step = torch.zeros((), dtype=torch.float32, device=device)
                args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
                args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)
                emb_det = None
                if mtp_active:
                    emb_det = model.embed.weight.detach()
                    if model.surface_rows is not None and model.surface_rows.numel() > 0:
                        emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

            for m_i, (
                ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
                idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, tok_ids_m,
            ) in enumerate(micro_inputs):
                is_last = (m_i == n_micro - 1)
                h = model.hidden(ids_1d, cu, mx)
                if head_drop_cur > 0.0 and model.training:
                    h = F.dropout(h, p=head_drop_cur, training=True)

                do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
                do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
                if a7_on and (do_m2 or do_m3):
                    h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(
                        h, idx2 if do_m2 else None, idx3 if do_m3 else None, True
                    )
                else:
                    h_for_ce, h2_in, h3_in = h, None, None

                if a7_on:
                    loss_m = CK.FusedDenseBF16CE.apply(
                        h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                        (opt.g_head_sh if is_last else None),
                        (head_works if is_last else None),
                        None,
                        conj_m, beta_conj_cur, True, 0.0,
                        (m_i > 0), is_last, True, 0,
                    )
                else:
                    ws_cur = ce_ws_ref if ce_ws_ref is not None else ce_ws
                    if n_micro == 1:
                        loss_m = CK.FusedDenseBF16CE.apply(
                            h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], w_work, 1.0, ws_cur, opt.g_head_sh, head_works, args_stats_out,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                    else:
                        loss_m = CK.FusedDenseBF16CE.apply(
                            h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], (w_work if m_i == 0 else None), 1.0, ws_cur, None, None, args_stats_out,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                        gW_acc.add_(ws_cur.gW_fp32_pad)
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
                    if a7_on:
                        e_all = (
                            LEX.embed(tok_ids_m, model.embed.weight.detach(), model.surface_rows)
                            if tok_ids_m is not None
                            else None
                        )
                        m2 = idx2.numel() if do_m2 else 0
                        m3 = idx3.numel() if do_m3 else 0
                        if do_m2 and do_m3:
                            z2 = mtp_mod.head2(h2_in, e_all[:m2])
                            z3 = mtp_mod.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
                            loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                                z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats,
                                lam2_cur, lam3_cur, 8.0, mtp_ws, True,
                            )
                            tot_m = tot_m + loss_mtp
                        else:
                            if do_m2:
                                z2 = mtp_mod.head2(h2_in, e_all[:m2])
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2_pre, w2_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 1,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if do_m3:
                                z3 = mtp_mod.head3(h3_in, e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3])
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3_pre, w3_sel, None,
                                    w_stats, None, 8.0, mtp_ws, None, None, None,
                                    None, 0.0, False, 0.0, False, False, True, 2,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                    else:
                        if do_m2:
                            m2 = idx2.numel()
                            h2_in_s = h.index_select(0, idx2)
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                            z2 = mtp_mod.head2(h2_in_s, e1_2)
                            tgt2 = tgt_1d.index_select(0, idx2 + 1)
                            loss2 = CK.FusedDenseBF16CE.apply(
                                z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                                w_stats[1], None, 8.0, mtp_ws, None, None, None,
                                None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam2_cur * loss2
                        if do_m3:
                            m3 = idx3.numel()
                            h3_in_s = h.index_select(0, idx3)
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                            z3 = mtp_mod.head3(h3_in_s, e1_3, e2_3)
                            tgt3 = tgt_1d.index_select(0, idx3 + 2)
                            loss3 = CK.FusedDenseBF16CE.apply(
                                z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                                w_stats[2], None, 8.0, mtp_ws, None, None, None,
                                None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam3_cur * loss3

                tot_m.backward()

            if a7_on:
                loss_step, args_nll_sum, args_cnt_sum = ce_ws.read_step_stats()

            mtp_work = None
            if mtp_active and world > 1:
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        if p.grad is not None:
                            fv.copy_(p.grad)
                        p.grad = fv
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

            ws_cur_opt = ce_ws if a7_on else (ce_ws_ref if ce_ws_ref is not None else ce_ws)
            gW_src_for_gloo = ce_ws.gW_fp32_pad if a7_on else (gW_acc if (n_micro > 1) else ws_cur_opt.gW_fp32_pad)
            st = opt.step(
                lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
                mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            )

            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    if a7_on:
                        fused_mtp_opt.clip_and_step(mtp_lr)
                    else:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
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
            if args.a7_parity_steps > 0 or args.a7_abba_blocks > 0:
                run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, use_a7_p3=False)
            run_step(b_ids, b_cats, step_1idx=1, zero_lr=True, use_a7_p3=True)
            torch.cuda.synchronize()
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            del init_sd, init_mtp_sd
            mtp_opt = _make_mtp_opt()
            if fused_mtp_opt is not None:
                fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
        compile_s = round(time.perf_counter() - t_comp0, 2)

        parity_steps = max(0, int(args.a7_parity_steps))
        abba_blocks = max(0, int(args.a7_abba_blocks))
        ref_losses: list[float] = []
        ref_step_ms: list[float] = []
        if parity_steps > 0:
            snap_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            snap_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
            torch.manual_seed(133700 + args.seed * 100 + rank)
            np.random.seed(133700 + args.seed * 100 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
            ref_loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
            model.train()
            ms_buf = torch.zeros((), dtype=torch.float32, device=device)
            for s_ref in range(1, min(parity_steps, total_steps) + 1):
                r_ids, r_cats = ref_loader.next(device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t_r0 = time.perf_counter()
                r_loss, _, _, _ = run_step(r_ids, r_cats, step_1idx=s_ref, zero_lr=False, use_a7_p3=False)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                ms_buf.fill_((time.perf_counter() - t_r0) * 1000.0)
                r_loss_g = r_loss.detach().clone()
                if world > 1:
                    dist.all_reduce(ms_buf, op=dist.ReduceOp.MAX)
                    dist.all_reduce(r_loss_g, op=dist.ReduceOp.AVG)
                ref_step_ms.append(float(ms_buf.item()))
                ref_losses.append(float(r_loss_g.item()))
                if rank == 0 and (s_ref <= 3 or s_ref % 50 == 0 or s_ref == parity_steps):
                    print(
                        json.dumps(
                            {
                                "ref_step": s_ref,
                                "ref_loss": round(ref_losses[-1], 6),
                                "ref_rank_max_ms": round(ref_step_ms[-1], 3),
                            }
                        ),
                        flush=True,
                    )
            ref_loader.stop()
            model.load_state_dict({k: v.to(device) for k, v in snap_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in snap_mtp_sd.items()})
            del snap_sd, snap_mtp_sd
            mtp_opt = _make_mtp_opt()
            fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)
            mtp_flat_buf.zero_()
            opt.reset_from_model()
            opt.zero_grads()
            if world > 1:
                dist.barrier()
            if device.type == "cuda":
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

        loader = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
        model.train()
        step = 0
        stop_reason = "completed_frac"
        losses = []
        t_log = time.perf_counter()
        n_log = 0
        bench_mode = (parity_steps > 0 or abba_blocks > 0)
        cand_losses: list[float] = []
        cand_step_ms: list[float] = []
        abba_cand_ms: list[float] = []
        abba_stock_ms: list[float] = []
        abba_block_len = int(os.environ.get("A7_ABBA_BLOCK_LEN", "30"))
        abba_drop = min(5, max(0, abba_block_len - 1))
        bench_stop_step = (parity_steps + abba_blocks * abba_block_len) if bench_mode else 0
        cur_mode_a7 = True

        while step < total_steps:
            ids_bl, cats_bl = loader.next(device)
            next_step = step + 1
            step_use_a7 = True
            if bench_mode and next_step > parity_steps and abba_blocks > 0:
                blk_idx = (next_step - parity_steps - 1) // abba_block_len
                # Pattern A(True), B(False), B(False), A(True), ...
                step_use_a7 = ((blk_idx % 4) in (0, 3))
                if step_use_a7 != cur_mode_a7 and fused_mtp_opt is not None:
                    if cur_mode_a7 and not step_use_a7:
                        fused_mtp_opt.sync_to_torch_opt()
                    elif not cur_mode_a7 and step_use_a7:
                        fused_mtp_opt.sync_from_torch_opt()
                    cur_mode_a7 = step_use_a7

            if bench_mode:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                clock.start()
                t_s0 = time.perf_counter()
                loss, args_nll, lr_fac, st = run_step(
                    ids_bl, cats_bl, step_1idx=next_step, zero_lr=False, use_a7_p3=step_use_a7
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_ms_local = (time.perf_counter() - t_s0) * 1000.0
                go = clock.stop()
                ms_t = torch.tensor(dt_ms_local, dtype=torch.float32, device=device)
                loss_g = loss.detach().clone()
                if world > 1:
                    dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                    dist.all_reduce(loss_g, op=dist.ReduceOp.AVG)
                rank_max_ms = float(ms_t.item())
                rank_avg_loss = float(loss_g.item())
                if next_step <= parity_steps:
                    cand_step_ms.append(rank_max_ms)
                    cand_losses.append(rank_avg_loss)
                elif abba_blocks > 0:
                    pos_in_blk = (next_step - parity_steps - 1) % abba_block_len
                    if pos_in_blk >= abba_drop:
                        if step_use_a7:
                            abba_cand_ms.append(rank_max_ms)
                        else:
                            abba_stock_ms.append(rank_max_ms)
            else:
                clock.start()
                loss, args_nll, lr_fac, st = run_step(ids_bl, cats_bl, step_1idx=next_step, zero_lr=False, use_a7_p3=True)
                go = clock.stop()

            step += 1
            losses.append(loss)
            n_log += 1

            if bench_mode and parity_steps > 0 and step == len(ref_losses):
                dlosses = [abs(c - r) for c, r in zip(cand_losses, ref_losses)]
                step1_dl = dlosses[0]
                max_dl = max(dlosses)
                fin_dl = dlosses[-1]
                s_tail = sorted(ref_step_ms[20:] if len(ref_step_ms) > 20 else ref_step_ms)
                c_tail = sorted(cand_step_ms[20:] if len(cand_step_ms) > 20 else cand_step_ms)
                s_med = s_tail[len(s_tail) // 2]
                c_med = c_tail[len(c_tail) // 2]
                if rank == 0:
                    rep_p = {
                        "parity_steps": len(ref_losses),
                        "step1_abs_dloss": round(step1_dl, 8),
                        "max_abs_dloss": round(max_dl, 8),
                        "final_abs_dloss": round(fin_dl, 8),
                        "ref_step1_loss": round(ref_losses[0], 6),
                        "cand_step1_loss": round(cand_losses[0], 6),
                        "ref_final_loss": round(ref_losses[-1], 6),
                        "cand_final_loss": round(cand_losses[-1], 6),
                        "pass_rule12b": bool(step1_dl <= 1e-4 and max_dl <= 0.14 and fin_dl <= 0.01),
                        "stock_median_ms_after_20": round(s_med, 3),
                        "cand_median_ms_after_20": round(c_med, 3),
                        "delta_ms_after_20": round(s_med - c_med, 3),
                        "pct_gain_after_20": round(100.0 * (s_med - c_med) / max(1e-6, s_med), 3),
                    }
                    print("A7_PART3_PARITY_200", json.dumps(rep_p), flush=True)
                    with open(os.path.join(args.out, "a7_part3_parity.json"), "w", encoding="utf-8") as fp_p:
                        json.dump(rep_p, fp_p, indent=2)

            if step % args.log_every == 0 or step <= 3 or step == total_steps or not go or (bench_mode and step == bench_stop_step):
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

            if bench_mode and bench_stop_step > 0 and step >= bench_stop_step:
                if abba_cand_ms and abba_stock_ms and rank == 0:
                    ac_s = sorted(abba_cand_ms)
                    as_s = sorted(abba_stock_ms)
                    ac_med = ac_s[len(ac_s) // 2]
                    as_med = as_s[len(as_s) // 2]
                    rep_a = {
                        "abba_blocks": abba_blocks,
                        "n_samples_each": len(ac_s),
                        "abba_stock_median_ms": round(as_med, 3),
                        "abba_cand_median_ms": round(ac_med, 3),
                        "abba_delta_ms": round(as_med - ac_med, 3),
                        "abba_pct_gain": round(100.0 * (as_med - ac_med) / max(1e-6, as_med), 3),
                    }
                    print("A7_PART3_ABBA", json.dumps(rep_a), flush=True)
                    with open(os.path.join(args.out, "a7_part3_abba.json"), "w", encoding="utf-8") as fp_a:
                        json.dump(rep_a, fp_a, indent=2)
                stop_reason = "a7_parity_done"
                break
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
    finally:
        exc_active = sys.exc_info()[0] is not None
        if exc_active:
            import traceback
            print(f"[rank {rank}] UNCAUGHT EXCEPTION in train.py:", file=sys.stderr, flush=True)
            traceback.print_exc()
            sys.stdout.flush()
            sys.stderr.flush()
        if loader is not None:
            loader.stop()
        if logf is not None:
            logf.close()
        if stream is not None:
            stream.toks.clear()
            stream.cats.clear()
            stream = None
        if (not exc_active) and use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
        if (not exc_active) and use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
