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

_ORIG_JUDGE_TMPDIR = os.environ.get("TMPDIR")
_pid_jit_root = f"/tmp/nanotb_a1_{os.getuid()}_p{os.getpid()}"
for _sub in ("tmp", "triton", "inductor", "torch_ext", "nv_cache"):
    os.makedirs(os.path.join(_pid_jit_root, _sub), mode=0o755, exist_ok=True)
os.environ["TMPDIR"] = f"{_pid_jit_root}/tmp"
os.environ["TEMP"] = f"{_pid_jit_root}/tmp"
os.environ["TMP"] = f"{_pid_jit_root}/tmp"
tempfile.tempdir = f"{_pid_jit_root}/tmp"
os.environ["TRITON_CACHE_DIR"] = f"{_pid_jit_root}/triton"
os.environ["TORCHINDUCTOR_CACHE_DIR"] = f"{_pid_jit_root}/inductor"
os.environ["TORCH_EXTENSIONS_DIR"] = f"{_pid_jit_root}/torch_ext"
os.environ["CUDA_CACHE_PATH"] = f"{_pid_jit_root}/nv_cache"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
atexit.register(shutil.rmtree, _pid_jit_root, True)

# Primary Main Line v2 ablation knob: fraction of the 1-epoch all-data session order (`0 < FRAC <= 1.0`).
# Default `FRAC = 0.1` (~11,994 steps, ~6.29B CopyTikTok tokens, ~1.4 h on 8xH100).
FRAC = float(os.environ.get("V2_FRAC", "0.1"))

import argparse
import datetime
import json
import math
import queue
import sys
import threading
import gc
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
import cuda_kernels as CK
import data_prep as DP
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ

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
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--wall_reserve_s", type=float, default=90.0)
    ap.add_argument("--a1_bench", type=int, default=1,
                    help="[KERNEL][A1] pre-clock standalone 130M/300M/520M op bench + FP32 ref test (1 = on, 0 = off)")
    ap.add_argument("--ab_steps", type=int, default=200,
                    help="[KERNEL][A1] pre-clock ABBA steps per arm (a1, g1, g1, a1) from seed, 0 = off")
    ap.add_argument("--max_steps", type=int, default=330, help="stop clocked loop after this many steps (0 = off)")
    ap.add_argument("--all3_ab", type=int, default=1, help="Run 130M + 300M + 520M 4-arm ABBA in one job")
    ap.add_argument("--ab_allow_cpu", type=int, default=0, help="Allow miniature CPU test of multi-shape ABBA")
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
    rank_env = int(os.environ.get("RANK", 0)) if use_ddp else 0
    world_env = int(os.environ.get("WORLD_SIZE", 1)) if use_ddp else 1
    local = int(os.environ.get("LOCAL_RANK", 0))

    run_a1_bench = (args.a1_bench == 1) or (args.a1_bench < 0 and os.environ.get("NANOTB_SMOKE") == "1")
    pre_pg_bench_payload = None
    if run_a1_bench and use_cuda:
        import a1_fwd64_bench
        pre_pg_bench_payload = a1_fwd64_bench.run_pre_pg_bench(rank_env, world_env, local, args.out)

    if use_ddp:
        dist.init_process_group(backend, timeout=datetime.timedelta(minutes=30))
        rank, world = dist.get_rank(), dist.get_world_size()
    else:
        rank, world = 0, 1
    if use_cuda:
        torch.cuda.set_device(local)
        device = torch.device("cuda", local)
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device("cpu")
    try:
        torch._dynamo.config.cache_size_limit = 64
        torch._dynamo.config.accumulated_cache_size_limit = 256
    except Exception:
        pass

    if pre_pg_bench_payload is not None:
        import a1_fwd64_bench
        a1_fwd64_bench.finalize_post_pg_bench(pre_pg_bench_payload, rank, world, args.out)

    T = int(args.seq_len)
    B = max(world, int(args.batch))
    if device.type == "cpu":
        T = min(T, 256)
        B = min(B, max(world, 2))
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
    train_completed_ok = False
    try:
        if _ORIG_JUDGE_TMPDIR and os.path.isdir(_ORIG_JUDGE_TMPDIR):
            tempfile.tempdir = _ORIG_JUDGE_TMPDIR
        try:
            ctok, ctok_path, stream, tmp_store_dir, prep_info = DP.build_sandbox_frac_store(
                data_dir=args.data,
                out_dir=args.out,
                seed=args.seed,
                frac=float(args.frac),
                T=T,
                B=(max(B, 32) if (args.all3_ab and (device.type == "cuda" or args.ab_allow_cpu == 1)) else B),
                rank=rank,
                world=world,
                use_ddp=use_ddp,
                is_cpu_only=(device.type == "cpu"),
            )
        finally:
            tempfile.tempdir = f"{_pid_jit_root}/tmp"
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
                obj = [{}, []]
                if rank == 0:
                    try:
                        ch, ln = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=20)
                        obj = [ch, ln]
                    except Exception:
                        traceback.print_exc()
                        obj = [{c_v: "sr54" for c_v in cs_list}, []]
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

        if args.ab_steps > 0 and (device.type == "cuda" or args.ab_allow_cpu == 1):
            import inkling_attn_fused as IAF
            import sr08_attn_fwd64 as A1F

            if args.all3_ab == 1:
                if device.type == "cuda":
                    ab_shapes = [
                        ("130M", dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64, batch=16, micro=2, act_ckpt=0)),
                        ("300M", dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64, batch=16, micro=2, act_ckpt=0)),
                        ("520M", dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64, batch=32, micro=1, act_ckpt=0)),
                    ]
                else:
                    # Miniature CPU 2-rank DDP verification exercising GQA=4, GQA=3, n_micro=1, and n_micro=2
                    ab_shapes = [
                        ("130M_cpu", dict(layers=2, hidden=128, inter=256, heads=4, kv_heads=1, head_dim=64, batch=2, micro=1, act_ckpt=0)),
                        ("300M_cpu", dict(layers=2, hidden=192, inter=384, heads=3, kv_heads=1, head_dim=64, batch=2, micro=1, act_ckpt=0)),
                        ("520M_cpu", dict(layers=2, hidden=128, inter=256, heads=4, kv_heads=1, head_dim=64, batch=4, micro=1, act_ckpt=0)),
                    ]
            else:
                ab_shapes = [
                    (
                        f"L{args.layers}_D{args.hidden}",
                        dict(
                            layers=int(args.layers), hidden=int(args.hidden), inter=int(args.inter),
                            heads=int(args.heads), kv_heads=int(args.kv_heads), head_dim=int(args.head_dim),
                            batch=int(args.batch), micro=int(args.micro), act_ckpt=int(args.act_ckpt),
                        ),
                    )
                ]

            # Free outer 130M model/opt/workspaces during multi-shape ABBA so 520M has full 80 GiB HBM headroom
            del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, mtp_flat_buf, mtp_flat_views, mtp_params, mtp_zero_amask
            if gW_acc is not None:
                del gW_acc
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            all_ab_reports = {}
            for sh_name, spec in ab_shapes:
                B_s = max(world, int(spec["batch"]))
                if B_s % world != 0:
                    B_s = ((B_s + world - 1) // world) * world
                bl_s = B_s // world
                micro_s = min(bl_s, max(1, int(spec["micro"])))
                while bl_s % micro_s != 0 and micro_s > 1:
                    micro_s -= 1
                n_micro_s = bl_s // micro_s
                N_micro_s = micro_s * T

                if device.type == "cuda":
                    if kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                        cs_s = sorted({int(spec["hidden"]), int(spec["kv_heads"]) * int(spec["head_dim"])})
                        obj_s = [{}, []]
                        if rank == 0:
                            try:
                                ch_s, ln_s = inkling_static_sconv.select_bwd_impl(device, cs_s, N=N_micro_s, iters=20)
                                obj_s = [ch_s, ln_s]
                            except Exception:
                                traceback.print_exc()
                                obj_s = [{c_v: "sr54" for c_v in cs_s}, []]
                        if world > 1:
                            dist.broadcast_object_list(obj_s, src=0)
                        inkling_static_sconv.BWD_IMPL.clear()
                        inkling_static_sconv.BWD_IMPL.update(obj_s[0])
                        if rank == 0:
                            for line in obj_s[1]:
                                print(f"[{sh_name}] {line}", flush=True)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)

                if args.compile and device.type == "cuda":
                    torch._dynamo.reset()
                    M.compile_blocks()
                    OZ.compile_optim_helpers()

                s_ns = argparse.Namespace(**vars(args))
                for k_sp, v_sp in spec.items():
                    setattr(s_ns, k_sp, v_sp)
                total_steps_s = max(1, stream.n // B_s)
                mcfg_s = build_model_config(s_ns, ctok)
                model_s = M.Inkling2Mini(mcfg_s).to(device)
                model_s.init_weights(args.seed)
                model_s.surface_rows = surf_rows_all
                LEX.zero_non_owner_(model_s.embed.weight.data, surf_rows_all)
                model_s.head_surface_rows = surf_rows_all
                LEX.zero_non_owner_(model_s.lm_head.weight.data, surf_rows_all)

                if device.type == "cuda":
                    CK.verify_dense_bf16_ce(ctok.vocab_size, mcfg_s["hidden"], device)

                batch_mult_s = float(B_s) / 16.0
                sde_mult_s = (batch_mult_s ** 0.35) if batch_mult_s > 1.001 else 1.0
                base_scale_s = ((512.0 / float(mcfg_s["hidden"])) ** 0.5) * float(args.lr_mult) * sde_mult_s
                peak_lr_s = 0.02 * base_scale_s
                peak_adam_lr_s = 0.008 * base_scale_s
                peak_mtp_lr_s = 0.003 * base_scale_s
                warmup_steps_s = min(200, max(1, total_steps_s // 100))

                opt_s = OZ.ShardedInklingMuonH(
                    model_s, rank=rank, world=world, horizon_b2=True,
                    mom_warm_steps=min(200, max(2, total_steps_s // 20)),
                    emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
                )
                if args.compile and device.type == "cuda":
                    opt_s.warmup_compiled_helpers()

                mtp_cap_micro_s = max(16, min(int(args.mtp_cap) // n_micro_s, N_micro_s))
                mtp_mod_s = ToolCallMTPAdapter(mcfg_s["hidden"], eps=mcfg_s["eps"]).to(device)
                mtp_mod_s.init_weights(args.seed)
                mtp_params_s = list(mtp_mod_s.parameters())
                mtp_flat_numel_s = sum(p.numel() for p in mtp_params_s)
                mtp_flat_buf_s = torch.zeros(mtp_flat_numel_s, dtype=torch.float32, device=device)
                mtp_flat_views_s = []
                off_ms = 0
                for p in mtp_params_s:
                    nm = p.numel()
                    fv = mtp_flat_buf_s[off_ms : off_ms + nm].view_as(p)
                    mtp_flat_views_s.append(fv)
                    p.grad = fv
                    off_ms += nm

                def _make_mtp_opt_s():
                    return torch.optim.AdamW(
                        mtp_params_s, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
                        fused=(device.type == "cuda"),
                    )

                mtp_opt_s = _make_mtp_opt_s()
                mtp_ws_s = CK.DenseBF16CEWorkspace(
                    chunk=mtp_cap_micro_s, vocab=ctok.vocab_size, hidden=mcfg_s["hidden"],
                    device=device, world=1, alloc_wgrad=False,
                )
                mtp_zero_amask_s = torch.zeros(mtp_cap_micro_s, dtype=torch.float32, device=device)
                ce_chunk_eff_s = min(int(args.ce_chunk), N_micro_s)
                ce_ws_s = CK.DenseBF16CEWorkspace(
                    chunk=ce_chunk_eff_s, vocab=ctok.vocab_size, hidden=mcfg_s["hidden"],
                    device=device, world=world, surf_rows=model_s.head_surface_rows,
                )
                gW_acc_s = torch.zeros_like(ce_ws_s.gW_fp32_pad) if n_micro_s > 1 else None
                head_works_s: list = []

                ab_sd_cpu = {k: v.detach().cpu().clone() for k, v in model_s.state_dict().items()}
                ab_mtp_sd_cpu = {k: v.detach().cpu().clone() for k, v in mtp_mod_s.state_dict().items()}

                def _run_step_s(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
                    t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_schedule(
                        step_1idx=step_1idx, total_steps=total_steps_s, peak_lr=peak_lr_s,
                        warmup_steps=warmup_steps_s, anneal_min=anneal_min,
                    )
                    if zero_lr:
                        lr_cur = 0.0
                    adam_lr_cur = peak_adam_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                    af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = compute_aux_schedules(
                        t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min,
                    )
                    w_lut_cur = (
                        af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
                        + w6_cur * w_synth_lut + w7_cur * w_copy_lut
                    )
                    mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
                    micro_inputs = []
                    w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                    for m_i in range(n_micro_s):
                        ids_2d = ids_bl[m_i * micro_s : (m_i + 1) * micro_s]
                        cats_2d = cats_bl[m_i * micro_s : (m_i + 1) * micro_s]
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
                                k2 = min(mtp_cap_micro_s, N_loc - 1)
                                jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                                _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                                w2_sel = w2_cand.index_select(0, idx2)
                                w2_tot_sum = w2_tot_sum + w2_sel.sum()
                            if lam3_cur > 0.0 and N_loc >= 3:
                                valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                                w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                                k3 = min(mtp_cap_micro_s, N_loc - 2)
                                jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                                _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                                w3_sel = w3_cand.index_select(0, idx3)
                                w3_tot_sum = w3_tot_sum + w3_sel.sum()
                        micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

                    w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
                    w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
                    opt_s.zero_grads()
                    mtp_flat_buf_s.zero_()
                    for fv, p in zip(mtp_flat_views_s, mtp_params_s):
                        if p.grad is not fv:
                            p.grad = fv
                    head_works_s.clear()
                    if gW_acc_s is not None:
                        gW_acc_s.zero_()
                    loss_step = torch.zeros((), dtype=torch.float32, device=device)
                    W_det = opt_s.head_act.detach() if mtp_active else None
                    emb_det = None
                    if mtp_active:
                        emb_det = model_s.embed.weight.detach()
                        if model_s.surface_rows is not None and model_s.surface_rows.numel() > 0:
                            emb_det = LEX.compose_vocab(emb_det, model_s.surface_rows)
                    for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                        is_last = (m_i == n_micro_s - 1)
                        h = model_s.hidden(ids_1d, cu, mx)
                        if head_drop_cur > 0.0 and model_s.training:
                            h = F.dropout(h, p=head_drop_cur, training=True)
                        if n_micro_s == 1:
                            loss_m = CK.FusedDenseBF16CE.apply(
                                h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats[0], w_work, 1.0, ce_ws_s, opt_s.g_head_sh, head_works_s, args_stats_out,
                                conj_m, beta_conj_cur, True, 0.0,
                            )
                        else:
                            loss_m = CK.FusedDenseBF16CE.apply(
                                h, opt_s.head_act, tgt_1d, w_m, a_mask_m,
                                w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws_s, None, None, args_stats_out,
                                conj_m, beta_conj_cur, True, 0.0,
                            )
                            gW_acc_s.add_(ce_ws_s.gW_fp32_pad)
                            if is_last:
                                if world > 1 and dist.get_backend() != "gloo":
                                    head_works_s.append(
                                        dist.reduce_scatter_tensor(opt_s.g_head_sh, gW_acc_s, op=dist.ReduceOp.AVG, async_op=True)
                                    )
                                elif world > 1:
                                    head_works_s.append(dist.all_reduce(gW_acc_s, op=dist.ReduceOp.AVG, async_op=True))
                                else:
                                    opt_s.g_head_sh.copy_(gW_acc_s[: opt_s.g_head_sh.shape[0]])
                        loss_step = loss_step + loss_m.detach()
                        tot_m = loss_m
                        if mtp_active:
                            if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                                m2 = idx2.numel()
                                h2_in = h.index_select(0, idx2)
                                e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                                z2 = mtp_mod_s.head2(h2_in, e1_2)
                                tgt2 = tgt_1d.index_select(0, idx2 + 1)
                                loss2 = CK.FusedDenseBF16CE.apply(
                                    z2, W_det, tgt2, w2_sel, mtp_zero_amask_s[:m2],
                                    w_stats[1], None, 8.0, mtp_ws_s, None, None, None,
                                    None, 0.0, False, 0.0,
                                )
                                tot_m = tot_m + lam2_cur * loss2
                            if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                                m3 = idx3.numel()
                                h3_in = h.index_select(0, idx3)
                                e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                                e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                                z3 = mtp_mod_s.head3(h3_in, e1_3, e2_3)
                                tgt3 = tgt_1d.index_select(0, idx3 + 2)
                                loss3 = CK.FusedDenseBF16CE.apply(
                                    z3, W_det, tgt3, w3_sel, mtp_zero_amask_s[:m3],
                                    w_stats[2], None, 8.0, mtp_ws_s, None, None, None,
                                    None, 0.0, False, 0.0,
                                )
                                tot_m = tot_m + lam3_cur * loss3
                        tot_m.backward()

                    mtp_work = None
                    if mtp_active and world > 1:
                        for fv, p in zip(mtp_flat_views_s, mtp_params_s):
                            if p.grad is not fv:
                                if p.grad is not None:
                                    fv.copy_(p.grad)
                                p.grad = fv
                        mtp_work = dist.all_reduce(mtp_flat_buf_s, op=dist.ReduceOp.AVG, async_op=True)
                    gW_src_for_gloo = gW_acc_s if (n_micro_s > 1) else ce_ws_s.gW_fp32_pad
                    opt_s.step(
                        lr_cur, adam_lr_cur, gW_src_for_gloo, head_works_s,
                        mom_cd_frac=mom_cd_cur, batch_mult=batch_mult_s, fball_radius_scale=1.0,
                    )
                    if mtp_active:
                        if mtp_work is not None:
                            mtp_work.wait()
                        if lr_cur > 0.0:
                            mtp_norm = mtp_flat_buf_s.norm()
                            mtp_flat_buf_s.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                            mtp_lr = peak_mtp_lr_s * (lr_cur / max(1e-12, peak_lr_s))
                            for grp in mtp_opt_s.param_groups:
                                grp["lr"] = mtp_lr
                            mtp_opt_s.step()
                    return loss_step

                def _ab_reset_s(a1_on: bool):
                    new_mtp_o = _make_mtp_opt_s()
                    IAF.InklingAttnFused.A1_FWD = bool(a1_on)
                    for key in [key for key in IAF._GL_STATE if key[0] == "fwd"]:
                        del IAF._GL_STATE[key]
                    A1F._SR08_PICK.clear()
                    model_s.load_state_dict({k: v.to(device) for k, v in ab_sd_cpu.items()})
                    mtp_mod_s.load_state_dict({k: v.to(device) for k, v in ab_mtp_sd_cpu.items()})
                    mtp_flat_buf_s.zero_()
                    opt_s.reset_from_model()
                    opt_s.zero_grads()
                    torch.manual_seed(133700 + args.seed * 100 + rank)
                    np.random.seed(133700 + args.seed * 100 + rank)
                    if device.type == "cuda":
                        torch.cuda.manual_seed(133700 + args.seed * 100 + rank)
                    return new_mtp_o

                if args.compile and device.type == "cuda":
                    mtp_opt_s = _ab_reset_s(True)
                    warm_l = InklingLoader(stream, B_s, rank, world, 42 + args.seed, start_step=0, pin=True)
                    w_ids, w_cats = warm_l.next(device)
                    warm_l.stop()
                    _run_step_s(w_ids, w_cats, step_1idx=1, zero_lr=True)
                    torch.cuda.synchronize()
                    del w_ids, w_cats

                IAF._GL_STATE.clear()
                ab_s = {}
                for arm in ("a1", "g1", "g1", "a1"):
                    mtp_opt_s = _ab_reset_s(arm == "a1")
                    ab_loader = InklingLoader(stream, B_s, rank, world, 42 + args.seed, start_step=0, pin=(device.type == "cuda"))
                    ls, ts = [], []
                    for s_ab in range(args.ab_steps):
                        ids_bl, cats_bl = ab_loader.next(device)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        t_ab = time.perf_counter()
                        loss_t = _run_step_s(ids_bl, cats_bl, step_1idx=s_ab + 1, zero_lr=False)
                        if device.type == "cuda":
                            torch.cuda.synchronize()
                        ls.append(float(loss_t.item()))
                        ts.append(time.perf_counter() - t_ab)
                    ab_loader.stop()
                    tt = torch.tensor(ts, dtype=torch.float64, device=device)
                    if world > 1:
                        dist.all_reduce(tt, op=dist.ReduceOp.MAX)
                    ms_list = [x * 1000.0 for x in tt.tolist()]
                    ab_s.setdefault(arm, []).append((ls, ms_list))
                    if rank == 0:
                        try:
                            picks = sorted(f"{k[0]}_{int(k[1])}:{f.__name__}" for k, f in IAF._GL_STATE.items())
                            a1_picks = sorted(f"{k}:{getattr(v, '__name__', v)}" for k, v in A1F._SR08_PICK.items())
                            tail_ms = ms_list[20:] if len(ms_list) > 20 else ms_list
                            print(
                                f"[ab][{sh_name}] arm {arm} done: median ms {float(np.median(tail_ms)):.2f} "
                                f"loss@1 {ls[0]:.6f} loss@end {ls[-1]:.6f} picks {picks} a1={a1_picks}",
                                flush=True,
                            )
                        except Exception:
                            traceback.print_exc()

                peak_gb_s = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if device.type == "cuda" else 0.0
                if rank == 0:
                    try:
                        n = args.ab_steps
                        la, lg = np.array([r[0] for r in ab_s["a1"]]), np.array([r[0] for r in ab_s["g1"]])
                        ma = [float(np.median(r[1][20:] if len(r[1]) > 20 else r[1])) for r in ab_s["a1"]]
                        mg = [float(np.median(r[1][20:] if len(r[1]) > 20 else r[1])) for r in ab_s["g1"]]
                        d = np.abs(la[0] - lg[0])
                        rep_ = {
                            "shape_name": sh_name,
                            "steps": n,
                            "shape": f"L{spec['layers']}_D{spec['hidden']}_I{spec['inter']}_H{spec['heads']}kv{spec['kv_heads']}_B{B_s}m{micro_s}",
                            "median_ms_a1": [round(x, 2) for x in ma],
                            "median_ms_g1": [round(x, 2) for x in mg],
                            "mean_median_ms_a1": round(float(np.mean(ma)), 2),
                            "mean_median_ms_g1": round(float(np.mean(mg)), 2),
                            "speedup": round(float(np.mean(mg) / np.mean(ma)), 4),
                            "saved_ms_per_step": round(float(np.mean(mg) - np.mean(ma)), 2),
                            "dloss_step1": float(d[0]),
                            "max_dloss": float(d.max()),
                            "final_dloss": float(d[-1]),
                            "rerun_a1_max": float(np.abs(la[0] - la[1]).max()),
                            "rerun_g1_max": float(np.abs(lg[0] - lg[1]).max()),
                            "peak_mem_gb": peak_gb_s,
                            "loss_a1_every20": [round(float(x), 5) for x in la[0][::max(1, min(20, n))]],
                            "loss_g1_every20": [round(float(x), 5) for x in lg[0][::max(1, min(20, n))]],
                        }
                        print(f"[ab][{sh_name}] RESULT " + json.dumps(rep_), flush=True)
                        all_ab_reports[sh_name] = {"summary": rep_, "arms": ab_s}
                        os.makedirs(args.out, exist_ok=True)
                        with open(os.path.join(args.out, "ab_result.json"), "w", encoding="utf-8") as f:
                            json.dump(all_ab_reports, f)
                    except Exception:
                        traceback.print_exc()

                del model_s, opt_s, mtp_mod_s, mtp_opt_s, mtp_ws_s, ce_ws_s
                del mtp_flat_buf_s, mtp_flat_views_s, mtp_params_s, mtp_zero_amask_s, ab_sd_cpu, ab_mtp_sd_cpu
                if gW_acc_s is not None:
                    del gW_acc_s
                IAF._BOUNDS_CACHE.clear()
                IAF._BOUNDS_OWNER = (None, None, -1, -1)
                IAF._GL_STATE.clear()
                A1F._SR08_PICK.clear()
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Rebuild clean outer 130M model/opt/workspaces for clocked training + Dev scoring export
            IAF.InklingAttnFused.A1_FWD = True
            if device.type == "cuda" and kernel_set == "gd_joint_opt" and hasattr(inkling_static_sconv, "select_bwd_impl"):
                inkling_static_sconv.BWD_IMPL.clear()
                inkling_static_sconv.BWD_IMPL.update(sconv_bwd_choice)
            if args.compile and device.type == "cuda":
                torch._dynamo.reset()
                M.compile_blocks()
                OZ.compile_optim_helpers()
            model = M.Inkling2Mini(mcfg).to(device)
            model.init_weights(args.seed)
            model.surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
            model.head_surface_rows = surf_rows_all
            LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
            opt = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world, horizon_b2=True,
                mom_warm_steps=min(200, max(2, total_steps // 20)),
                emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
            )
            if args.compile and device.type == "cuda":
                opt.warmup_compiled_helpers()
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
            mtp_opt = _make_mtp_opt()
            mtp_ws = CK.DenseBF16CEWorkspace(
                chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
            )
            mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
            ce_ws = CK.DenseBF16CEWorkspace(
                chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
                surf_rows=model.head_surface_rows,
            )
            gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
            if args.compile and device.type == "cuda":
                init_sd2 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                init_mtp_sd2 = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
                warm_loader2 = InklingLoader(stream, B, rank, world, 42 + args.seed, start_step=0, pin=True)
                b_ids2, b_cats2 = warm_loader2.next(device)
                warm_loader2.stop()
                run_step(b_ids2, b_cats2, step_1idx=1, zero_lr=True)
                torch.cuda.synchronize()
                model.load_state_dict({k: v.to(device) for k, v in init_sd2.items()})
                mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd2.items()})
                del init_sd2, init_mtp_sd2, b_ids2, b_cats2
                mtp_opt = _make_mtp_opt()
                mtp_flat_buf.zero_()
                opt.reset_from_model()
                opt.zero_grads()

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
            if args.max_steps and step >= args.max_steps:
                stop_reason = "max_steps"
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
        train_completed_ok = True
    except BaseException:
        import traceback
        sys.stderr.write(f"[rank {rank}] UNHANDLED EXCEPTION in train.py:\n{traceback.format_exc()}\n")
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
        if train_completed_ok and use_ddp and dist.is_initialized():
            dist.barrier()
        if rank == 0 and tmp_store_dir and os.path.isdir(tmp_store_dir):
            shutil.rmtree(tmp_store_dir, ignore_errors=True)
        if train_completed_ok and use_ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
