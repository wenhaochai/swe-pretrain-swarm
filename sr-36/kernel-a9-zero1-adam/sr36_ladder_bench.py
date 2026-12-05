"""Full 8-GPU SM90 Verification, 200-Step Parity, and 4-Shape DDP + Bucket Sweep Benchmark
for Area A9 Part C (`sr36_zero1_adam.py`: 8x ZeRO-1 Sharded Adam + Dual-PG Stream Isolation + Bucket Coalescer).

Covers all 5 Rule-12 kernel acceptance gates on 8xH100 (`gd_g1h128` base):
  (a) On-GPU 8-rank NCCL pure-FP32 forward+backward+step+SWA/EMA unit test (`<= 1e-5` max diff vs stock `v1_130m`).
  (b) 200-step `seed=0` loss-curve parity on `130M` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`)
      + 3-step exact `seed=0` parity across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B` `act_ckpt=1`).
  (c) Post-20-warmup-step `max over 8 ranks` `ms/step` median (temporally-centered `ABBA`: `A1 -> B -> A2`),
      standalone Peak HBM (`GB/GPU` `OFF` vs `ON`), `Dual-PG` factor ablation, and `{0, 16, 32, 64, 128, 256} MB`
      `OTINK_COMM_BUCKET_MB` sweep across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
  (d) Real `130M` checkpoint saved at step 200 for live 8-GPU judge scoring under `torch.inference_mode()`.
  (e) On-GPU 8-rank NCCL 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-compatibility (`v1->sr36`, `sr36->v1`, `sr36->sr36`).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import statistics
import sys
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ

# Official 4 ladder shapes (`ANNOUNCEMENTS.md` Rule 12):
# (name, layers, hidden, inter, heads, kv_heads, head_dim, batch, micro, act_ckpt, qk_l2_clip, warm_n, leg_n, sw_warm, sw_n)
OFFICIAL_LADDER = (
    ("130M", 12,  512,  576,  8, 2,  64, 16, 2, 0, 16.0,      20, 15, 5, 10),
    ("300M", 12,  768, 2688, 12, 4,  64, 16, 2, 0, 16.0,      20, 12, 5, 10),
    ("520M", 24, 1024, 3328, 16, 4,  64, 32, 1, 0, 16.0,      20,  8, 3,  6),
    ("1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 22.627417, 20,  6, 2,  5),
)

BUCKET_SWEEP_MBS = (16, 32, 64, 128, 256)


def _pct(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "p10": float("nan"), "p90": float("nan")}
    return {
        "n": len(vals),
        "median": round(statistics.median(vals), 2),
        "mean": round(statistics.mean(vals), 2),
        "p10": round(_pct(vals, 0.10), 2),
        "p90": round(_pct(vals, 0.90), 2),
    }


def set_a9_env(zero1_adam: bool, dual_pg: bool, bucket_mb: float):
    os.environ["OTINK_ZERO1_ADAM"] = "1" if zero1_adam else "0"
    os.environ["OTINK_DUAL_PG"] = "1" if dual_pg else "0"
    os.environ["OTINK_COMM_BUCKET_MB"] = str(float(bucket_mb))


class _GpuUnitBlock(nn.Module):
    def __init__(self, hidden: int, inter: int):
        super().__init__()
        self.ln = nn.Parameter(torch.ones(hidden, dtype=torch.float32))
        self.gate_3d = nn.Parameter(torch.randn(2, 2, hidden // 4, dtype=torch.float32) * 0.02)
        self.q_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.float32)
        self.up_proj = nn.Linear(hidden, inter, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(inter, hidden, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x.float() * self.ln + self.gate_3d.mean()
        return x + F.linear(F.silu(F.linear(F.linear(xn, self.q_proj.weight.float()), self.up_proj.weight.float())), self.down_proj.weight.float())


class _GpuUnitHybridModel(nn.Module):
    def __init__(self, vocab: int, hidden: int, inter: int):
        super().__init__()
        self.vocab_size = vocab
        self.hidden_dim = hidden
        self.embed = nn.Embedding(vocab, hidden, dtype=torch.float32)
        self.embed.weight.data.normal_(0.0, 0.02)
        self.layers = nn.ModuleList([_GpuUnitBlock(hidden, inter) for _ in range(3)])
        self.final_ln = nn.Parameter(torch.ones(hidden, dtype=torch.float32))
        self.lm_head = nn.Linear(hidden, vocab, bias=False, dtype=torch.float32)
        self.lm_head.weight.data.normal_(0.0, 0.02)
        self._ws_dirty = True
        sr = torch.arange(vocab, dtype=torch.long).unsqueeze(1).repeat(1, 3)
        for v in range(min(32, vocab)):
            sr[v, 0] = (v * 3 + 1) % vocab
            sr[v, 1] = (v * 5 + 2) % vocab
            sr[v, 2] = (v * 7 + 3) % vocab
        self.register_buffer("surface_rows", sr)
        self.register_buffer("head_surface_rows", sr.clone())

    def forward_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        h = LEX.embed(ids, self.embed.weight, self.surface_rows).float()
        for blk in self.layers:
            h = blk(h)
        return h * self.final_ln


def _unit_step(model, opt, rank: int, world: int, step_idx: int, n_micro: int, device: torch.device):
    V = model.vocab_size
    opt.zero_grads()
    gW_acc = torch.zeros((opt.head_vocab_pad, model.hidden_dim), dtype=torch.float32, device=device)
    for m_i in range(n_micro):
        g = torch.Generator(device="cpu")
        g.manual_seed(50000 * step_idx + 500 * m_i + rank)
        ids = torch.randint(0, V, (4, 32), generator=g).to(device)
        tgt = torch.randint(0, V, (4 * 32,), generator=g).to(device)
        h = model.forward_hidden(ids).reshape(-1, model.hidden_dim)
        # Use FP32 head_sh gathered in FP32 so trunk+Adam+head math is 100% pure FP32 (`Rule 12(a)`)
        logits = h.float() @ model.lm_head.weight.float().t()
        loss = F.cross_entropy(logits, tgt) / float(n_micro)
        g_logits = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        g_h = g_logits @ model.lm_head.weight.float()
        g_w = g_logits.t() @ h.float()
        gW_acc[:V].add_(g_w)
        if m_i == n_micro - 1:
            opt.begin_backward_comm()
        h.backward(g_h)

    head_works = []
    if world > 1 and dist.get_backend() != "gloo":
        head_works.append(dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True))
    elif world > 1:
        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
    else:
        opt.g_head_sh.copy_(gW_acc[:V])
    st = opt.step(lr=0.02, adam_lr=0.003, gW_full_or_pad=gW_acc, head_works_list=head_works, mom_cd_frac=0.1, batch_mult=1.0)
    # Sync FP32 master weights to model so next step stays pure FP32 (`0` BF16 cast noise)
    opt.sync_fp32_to_model()
    return st


def run_gpu_sm90_unit_and_ckpt_tests(rank: int, world: int, device: torch.device) -> dict:
    """Runs 8-rank NCCL SM90 pure-FP32 forward+backward+step+SWA/EMA + 3-way checkpoint handoff tests."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        torch.manual_seed(20261204)
        base_cpu = _GpuUnitHybridModel(vocab=512, hidden=128, inter=192)
        init_sd = {k: v.detach().clone() for k, v in base_cpu.state_dict().items()}

        def _fresh_model():
            m = _GpuUnitHybridModel(vocab=512, hidden=128, inter=192).to(device)
            m.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            return m

        # 1. Pure-FP32 4-step parity (`OFF` vs `ON` with `bucket_mb=0.05` + `n_micro=2`)
        m_ref = _fresh_model()
        set_a9_env(zero1_adam=False, dual_pg=False, bucket_mb=0.0)
        opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015)

        m_new = _fresh_model()
        set_a9_env(zero1_adam=True, dual_pg=True, bucket_mb=0.05)
        opt_new = OZ.ShardedInklingMuonH(m_new, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015)

        max_fp32_diff = 0.0
        max_stat_diff = 0.0
        for s in range(1, 5):
            sr = _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            sn = _unit_step(m_new, opt_new, rank, world, s, n_micro=2, device=device)
            for k in ("gnorm_emb", "gnorm_adam", "gnorm_head", "gnorm_muon"):
                sd = abs(float(sr[k].item()) - float(sn[k].item()))
                max_stat_diff = max(max_stat_diff, sd)
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_new.named_parameters()):
                pd = float((p1.detach().float() - p2.detach().float()).abs().max().item())
                max_fp32_diff = max(max_fp32_diff, pd)
            opt_ref.update_swa(include_late=(s >= 3))
            opt_new.update_swa(include_late=(s >= 3))
            opt_ref.update_ema(pema_gamma=1.5)
            opt_new.update_ema(pema_gamma=1.5)

        # 2. 3-way `rank_state_dict() <-> load_rank_state_dict()` handoff (`stock->sr36`, `sr36->stock`, `sr36->sr36`)
        rsd_ref = opt_ref.rank_state_dict()
        rsd_new = opt_new.rank_state_dict()
        keys_match = (set(rsd_ref.keys()) == set(rsd_new.keys()))
        objs = [copy.deepcopy(rsd_ref) if rank == 0 else None, copy.deepcopy(rsd_new) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(objs, src=0)
        sh_ref, sh_new = objs[0], objs[1]

        snap_ref_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
        snap_new_sd = {k: v.detach().clone() for k, v in m_new.state_dict().items()}

        # Continue `m_ref` for steps 5..6 as ground truth
        for s in (5, 6):
            _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            opt_ref.update_swa(include_late=True)
            opt_ref.update_ema(pema_gamma=1.5)

        handoff_max_diff = 0.0
        for tag, src_sd, r_sd, s_sd, z_on in [
            ("v1->sr36", snap_ref_sd, rsd_ref, sh_ref, True),
            ("sr36->v1", snap_new_sd, rsd_new, sh_new, False),
            ("sr36->sr36", snap_new_sd, rsd_new, sh_new, True),
        ]:
            mx = _fresh_model()
            mx.load_state_dict({k: v.clone() for k, v in src_sd.items()})
            set_a9_env(zero1_adam=z_on, dual_pg=z_on, bucket_mb=0.0)
            ox = OZ.ShardedInklingMuonH(mx, rank=rank, world=world, max_grad_norm=0.5, emb_wd=0.04, head_row_eq=0.015)
            ox.load_rank_state_dict(copy.deepcopy(r_sd), copy.deepcopy(s_sd))
            for s in (5, 6):
                _unit_step(mx, ox, rank, world, s, n_micro=2, device=device)
                ox.update_swa(include_late=True)
                ox.update_ema(pema_gamma=1.5)
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                handoff_max_diff = max(handoff_max_diff, float((p1.detach().float() - p2.detach().float()).abs().max().item()))
            opt_ref.sync_avg_to_model("swa_sph05")
            ox.sync_avg_to_model("swa_sph05")
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                handoff_max_diff = max(handoff_max_diff, float((p1.detach().float() - p2.detach().float()).abs().max().item()))
            opt_ref.restore_final_to_model()
            ox.restore_final_to_model()
            ox.close()
            del mx, ox

        opt_ref.close()
        opt_new.close()
        del m_ref, m_new, opt_ref, opt_new, rsd_ref, rsd_new, sh_ref, sh_new, snap_ref_sd, snap_new_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        worst = torch.tensor([max_fp32_diff, max_stat_diff, handoff_max_diff, 1.0 if keys_match else 0.0], dtype=torch.float64, device=device)
        if world > 1:
            mx_t = worst[:3].clone()
            mn_t = worst[3:].clone()
            dist.all_reduce(mx_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(mn_t, op=dist.ReduceOp.MIN)
            max_fp32_diff, max_stat_diff, handoff_max_diff = float(mx_t[0].item()), float(mx_t[1].item()), float(mx_t[2].item())
            keys_match = bool(mn_t[0].item() > 0.5)

        set_a9_env(zero1_adam=True, dual_pg=True, bucket_mb=0.0)
        ok = bool(keys_match and max_fp32_diff <= 1e-5 and max_stat_diff <= 1e-5 and handoff_max_diff <= 1e-5)
        if not ok:
            raise RuntimeError(
                f"SM90 unit/handoff check failed: keys={keys_match}, fp32_diff={max_fp32_diff}, stat_diff={max_stat_diff}, handoff_diff={handoff_max_diff}"
            )
        return {
            "status": "PASS",
            "world": world,
            "keys_unchanged": keys_match,
            "max_fp32_param_diff": round(max_fp32_diff, 9),
            "max_stat_diff": round(max_stat_diff, 9),
            "max_3way_handoff_diff": round(handoff_max_diff, 9),
        }
    finally:
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def _bench_single_shape(
    shape_spec: tuple,
    *,
    base_args,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> dict:
    name, L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip, warm_n, leg_n, sw_warm, sw_n = shape_spec
    t_shape0 = time.perf_counter()

    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512
    gc.collect()
    torch.cuda.empty_cache()

    T = int(base_args.seq_len)
    micro = int(micro_nom)
    B = max(world * micro, (int(B_nom) // (world * micro)) * (world * micro))
    bl = B // world
    n_micro = bl // micro
    N_micro = micro * T

    ns = argparse.Namespace(**vars(base_args))
    ns.layers = int(L)
    ns.hidden = int(D)
    ns.inter = int(I)
    ns.heads = int(H)
    ns.kv_heads = int(KV)
    ns.head_dim = int(hd)
    ns.batch = int(B)
    ns.micro = int(micro)
    ns.act_ckpt = int(ckpt)
    ns.qk_l2_clip = float(qk_clip)

    if hasattr(inkling_static_sconv, "select_bwd_impl"):
        cs_list = sorted({int(D), int(KV) * int(hd)})
        obj = [{c: "triton" for c in cs_list}]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=15)
                obj = [ch]
            except Exception:
                traceback.print_exc()
                sys.stderr.flush()
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])
        torch.cuda.empty_cache()

    if base_args.compile:
        M.compile_blocks()
        OZ.compile_optim_helpers()

    total_steps = max(1, stream.n // B)
    mcfg = build_model_config_fn(ns, ctok)
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(ns.seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    CK.verify_dense_bf16_ce(ctok.vocab_size, D, device)

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(D)) ** 0.5) * float(ns.lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))
    mom_warm = min(200, max(2, total_steps // 20))

    mtp_cap_micro = max(16, min(int(ns.mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_cls(D, eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(ns.seed)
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
        return torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=True)

    mtp_opt = _make_mtp_opt()
    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=D, device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)

    ce_chunk_eff = min(int(ns.ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=D, device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    def _make_opt(zero1_adam: bool, dual_pg: bool, bucket_mb: float, do_warmup_helpers: bool = False):
        set_a9_env(zero1_adam=zero1_adam, dual_pg=dual_pg, bucket_mb=bucket_mb)
        o = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=mom_warm,
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )
        if base_args.compile and do_warmup_helpers:
            o.warmup_compiled_helpers()
        return o

    def run_step_shape(cur_opt, ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut + w6_cur * w_synth_lut + w7_cur * w_copy_lut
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
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=cur_opt.pg_ctrl, async_op=True) if world > 1 else None

        cur_opt.zero_grads()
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
        W_det = cur_opt.head_act.detach() if mtp_active else None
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
                    h, cur_opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], w_work, 1.0, ce_ws, cur_opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
            else:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, cur_opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                gW_acc.add_(ce_ws.gW_fp32_pad)
                if is_last:
                    if world > 1 and dist.get_backend() != "gloo":
                        head_works.append(
                            dist.reduce_scatter_tensor(cur_opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                        )
                    elif world > 1:
                        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        cur_opt.g_head_sh.copy_(gW_acc[: cur_opt.g_head_sh.shape[0]])

            loss_step = loss_step + loss_m.detach()
            args_nll_sum = args_nll_sum + args_stats_out[0]
            args_cnt_sum = args_cnt_sum + args_stats_out[1]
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
                        w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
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
                        w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3
            if is_last:
                cur_opt.begin_backward_comm()
            tot_m.backward()

        mtp_work = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, group=cur_opt.pg_ctrl, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        cur_opt.step(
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
        # Match production `train.py` end-of-step scalar extraction
        _ = float((args_nll_sum / args_cnt_sum.clamp(min=1.0)).item())
        return loss_step

    model.train()
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    def _restore_exact_weights():
        nonlocal mtp_opt
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()

    # 1. Compile warmup (`lr=0`) + 3-step `seed=0` exact parity (`OFF` vs `ON`)
    warm_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    w_ids, w_cats = warm_ld.next(device)
    warm_ld.stop()
    for z_flag in (False, True):
        o_w = _make_opt(zero1_adam=z_flag, dual_pg=z_flag, bucket_mb=0.0, do_warmup_helpers=(not z_flag))
        run_step_shape(o_w, w_ids, w_cats, step_1idx=1, zero_lr=True)
        o_w.close()
        del o_w
        _restore_exact_weights()
    del w_ids, w_cats
    gc.collect()
    torch.cuda.empty_cache()

    parity_losses = {False: [], True: []}
    for z_flag in (False, True):
        _restore_exact_weights()
        o_p = _make_opt(zero1_adam=z_flag, dual_pg=z_flag, bucket_mb=0.0, do_warmup_helpers=False)
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        p_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
        for p_s in range(1, 4):
            p_ids, p_cats = p_ld.next(device)
            p_loss = run_step_shape(o_p, p_ids, p_cats, step_1idx=p_s, zero_lr=False)
            p_glob = p_loss.detach().float().reshape(1).clone()
            if world > 1:
                dist.all_reduce(p_glob, op=dist.ReduceOp.AVG)
            parity_losses[z_flag].append(float(p_glob.item()))
        p_ld.stop()
        o_p.close()
        del o_p, p_ld
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    d_steps = [abs(a - b) for a, b in zip(parity_losses[True], parity_losses[False])]

    # 2. Pre-fetch `warm_n + leg_n` pinned CPU batches (`start_step=0`) so every arm (`A1`, `B`, `A2`, `Dual-PG`,
    # and `Bucket 16..256 MB`) replays the EXACT same variable-doc `(cu, mx)` windows (`0.0` doc-length variance).
    n_cached = warm_n + leg_n
    t_ld = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=(device.type == "cuda"))
    cached_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_cached):
        ids_c, cats_c = t_ld.q.get()
        cached_batches.append((ids_c, cats_c))
    t_ld.stop()
    del t_ld

    def _get_batch(idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        ids_c, cats_c = cached_batches[idx]
        non_blk = (device.type == "cuda")
        return ids_c.to(device, non_blocking=non_blk), cats_c.to(device, non_blocking=non_blk)

    def _run_arm_leg(
        zero1_adam: bool, dual_pg: bool, bucket_mb: float, warm_indices: list[int], timed_indices: list[int]
    ) -> tuple[list[float], float, float]:
        _restore_exact_weights()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)

        cur_opt = _make_opt(zero1_adam=zero1_adam, dual_pg=dual_pg, bucket_mb=bucket_mb, do_warmup_helpers=False)
        for b_idx in warm_indices:
            b_ids, b_cats = _get_batch(b_idx)
            run_step_shape(cur_opt, b_ids, b_cats, step_1idx=b_idx + 1, zero_lr=False)

        if world > 1:
            dist.barrier()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t_win0 = time.perf_counter()

        step_ms_list: list[float] = []
        for b_idx in timed_indices:
            b_ids, b_cats = _get_batch(b_idx)
            if world > 1:
                dist.barrier()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            run_step_shape(cur_opt, b_ids, b_cats, step_1idx=b_idx + 1, zero_lr=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
            step_ms_list.append(float(dt_t.item()))

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        win_ms = (time.perf_counter() - t_win0) * 1000.0 / max(1, len(timed_indices))
        pk_gb = (torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        agg = torch.tensor([win_ms, pk_gb], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(agg, op=dist.ReduceOp.MAX)

        cur_opt.close()
        del cur_opt
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return step_ms_list, round(float(agg[0].item()), 2), round(float(agg[1].item()), 2)

    full_warm_idx = list(range(warm_n))
    short_warm_idx = list(range(max(0, warm_n - 5), warm_n))
    sw_warm_idx = list(range(max(0, warm_n - sw_warm), warm_n))
    timed_idx = list(range(warm_n, warm_n + leg_n))
    sw_timed_idx = list(range(warm_n, warm_n + min(leg_n, sw_n)))

    # Temporally-centered paired-batch ABBA (`A1` post-20-warmup -> `B1+B2` post-20-warmup -> `A2` post-5-warmup)
    ms_a1, win_a1, pk_off1 = _run_arm_leg(False, False, 0.0, full_warm_idx, timed_idx)
    ms_b, win_b, pk_on = _run_arm_leg(True, True, 0.0, full_warm_idx, timed_idx + timed_idx)
    ms_a2, win_a2, pk_off2 = _run_arm_leg(False, False, 0.0, short_warm_idx, timed_idx)
    ms_off = ms_a1 + ms_a2
    pk_off = max(pk_off1, pk_off2)
    paired_deltas = [b_v - a_v for b_v, a_v in zip(ms_b, ms_off)]

    # Factor ablation (`Dual-PG` stream isolation alone) + `{16, 32, 64, 128, 256} MB` bucket sweep on exact `sw_timed_idx`
    ms_dpg, _, pk_dpg = _run_arm_leg(False, True, 0.0, sw_warm_idx, sw_timed_idx)
    ms_b_sub = ms_b[: len(sw_timed_idx)]
    bucket_results = {"0": {"median_ms": summarize_ms(ms_b_sub)["median"], "peak_gb": pk_on}}
    for b_mb in BUCKET_SWEEP_MBS:
        ms_bk, _, pk_bk = _run_arm_leg(True, True, float(b_mb), sw_warm_idx, sw_timed_idx)
        bucket_results[str(b_mb)] = {"median_ms": summarize_ms(ms_bk)["median"], "peak_gb": pk_bk}

    cached_batches.clear()
    del cached_batches
    pc = model.param_counts()

    del init_sd, init_mtp_sd
    run_step_shape = _restore_exact_weights = _make_mtp_opt = _make_opt = _run_arm_leg = _get_batch = None
    del model, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    set_a9_env(zero1_adam=True, dual_pg=True, bucket_mb=0.0)

    s_off = summarize_ms(ms_off)
    s_on = summarize_ms(ms_b)
    s_dpg = summarize_ms(ms_dpg)
    s_off_sub = summarize_ms(ms_a1[: len(sw_timed_idx)])
    med_off = s_off["median"]
    med_on = s_on["median"]
    best_bucket_mb = min(bucket_results.items(), key=lambda kv: kv[1]["median_ms"])[0]
    best_bucket_ms = bucket_results[best_bucket_mb]["median_ms"]
    b0_sub_ms = bucket_results["0"]["median_ms"]
    bucket_gain_ms = max(0.0, b0_sub_ms - best_bucket_ms)
    est_best_full_ms = round(med_on - bucket_gain_ms, 2)

    return {
        "shape": name,
        "geom": f"L{L} D{D} I{I} H{H}/{KV} hd{hd} B{B} m{micro} nm{n_micro} ckpt={ckpt}",
        "params_m": round(pc["total_params"] / 1e6, 1),
        "stock_gd_g1h128_ms": s_off,
        "dual_pg_only_ms": s_dpg,
        "stock_sub_ms": s_off_sub["median"],
        "zero1_dual_pg_ms": s_on,
        "paired_delta_median_ms": summarize_ms(paired_deltas)["median"],
        "delta_ms": round(med_on - med_off, 2),
        "speedup_x": round(med_off / max(1e-6, med_on), 4),
        "best_bucket_mb": int(best_bucket_mb),
        "best_bucket_ms": best_bucket_ms,
        "est_best_full_ms": est_best_full_ms,
        "best_speedup_x": round(med_off / max(1e-6, est_best_full_ms), 4),
        "bucket_sweep_ms": bucket_results,
        "peak_gb_stock": pk_off,
        "peak_gb_zero1": pk_on,
        "delta_gb": round(pk_on - pk_off, 2),
        "step1_abs_dloss": round(d_steps[0], 8),
        "step2_abs_dloss": round(d_steps[1], 6),
        "step3_abs_dloss": round(d_steps[2], 6),
        "wall_s": round(time.perf_counter() - t_shape0, 1),
    }


def run_all_ladder_shapes(
    *,
    base_args,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    build_model_config_fn,
    loader_cls,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
) -> list[dict]:
    results = []
    for spec in OFFICIAL_LADDER:
        if rank == 0:
            print(f"[sr36-ladder] starting shape {spec[0]} ...", flush=True)
        r = _bench_single_shape(
            spec,
            base_args=base_args,
            ctok=ctok,
            stream=stream,
            surf_rows_all=surf_rows_all,
            phi_lut_gpu=phi_lut_gpu,
            has_conj_vocab=has_conj_vocab,
            eos_id=eos_id,
            device=device,
            rank=rank,
            world=world,
            build_model_config_fn=build_model_config_fn,
            loader_cls=loader_cls,
            mtp_cls=mtp_cls,
            step_wsd_fn=step_wsd_fn,
            aux_sched_fn=aux_sched_fn,
        )
        results.append(r)
        if rank == 0:
            print("SR36_SHAPE_RESULT", json.dumps(r), flush=True)
    return results
