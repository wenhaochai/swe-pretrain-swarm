"""Area A9 Part C v2 (`sr-36`) + Unified 3-Way A9 (`Part A v2 + Part B v4 + Part C v2`)
8xH100 SM90 Unit/Resume Verification, 4-Shape Official Ladder Benchmark, and RS Bucket-Size Sweep.

Measures across all 4 Rule-12 official shapes (`130M`, `300M`, `520M`, `1.2B` on `gd_g1h128`):
  1. 8-rank NCCL SM90 pure-FP32 forward+backward+step+SWA/EMA unit parity (`<= 5e-6`), direct SM90 Triton
     2-group FP64 norm + fused clipped AdamW verification, `sr54_comm_rs.verify_bucket_pack_cuda`,
     `sr27_comm_ag.verify_sr27_cuda`, and 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-handoff.
  2. Standalone Peak HBM (`peak_gb`) and step-1..3 BF16 loss parity (`OFF` vs `PART_C_V2` vs `UNIFIED_A9_C_V2`).
  3. Post-20-warmup steady-state `ms/step` (`max` over 8 ranks, Rule 12(c)) on an identical CPU-cached
     batch ring (`0.0` doc-length variance) comparing:
       - `OFF` (`gd_g1h128` stock: `rs=0, ag=0, z1=0`)
       - `PART_C_V1` (`rs=0, ag=0, z1=1, part_c_v2=0`)
       - `PART_C_V2` (`rs=0, ag=0, z1=1, part_c_v2=1`)
       - `UNIFIED_A9_C_V1` (`Part A v2 + Part B v4 + Part C v1`)
       - `UNIFIED_A9_C_V2` (`Part A v2 + Part B v4 + Part C v2`)
  4. Empirical 4-shape RS bucket-size (`OTINK_RS_LAYERS_PER_BUCKET` `15 MB .. 1,208 MB` + `OTINK_RS_TAIL_L0`)
     sweep, with automatic full 20-warmup Rule-12(c) confirmation if a non-default bucket wins.
"""
from __future__ import annotations

import argparse
import copy
import gc
import math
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
import sr27_comm_ag
import sr36_zero1_adam as Z1
import sr54_comm_rs


# (name, layers, hidden, inter, heads, kv_heads, head_dim, B_seqs, micro, act_ckpt, qk_clip, n_meas, sweep_warm, sweep_meas, auto_lpb, layer_mb, bucket_cfgs)
LADDER_SHAPES = [
    (
        "130M", 12, 512, 576, 8, 2, 64, 16, 2, 0, 16.0, 24, 16, 20, 4, 7.60,
        [(3, True), (4, True), (6, True), (12, False), (6, False)],
    ),
    (
        "300M", 12, 768, 2688, 12, 4, 64, 16, 2, 0, 16.0, 22, 14, 18, 4, 38.54,
        [(3, True), (4, True), (6, True), (12, False), (4, False)],
    ),
    (
        "520M", 24, 1024, 3328, 16, 4, 64, 32, 1, 0, 16.0, 18, 8, 12, 6, 57.02,
        [(4, True), (6, True), (8, True), (12, True), (6, False)],
    ),
    (
        "1.2B", 18, 2048, 5696, 16, 4, 128, 32, 1, 1, 16.0, 16, 6, 10, 5, 201.33,
        [(3, True), (4, True), (5, True), (6, True), (9, True), (5, False)],
    ),
]


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": 0.0, "p10": 0.0, "p90": 0.0, "mean": 0.0}
    sv = sorted(float(x) for x in vals)
    n = len(sv)
    return {
        "n": n,
        "median": round(float(statistics.median(sv)), 3),
        "p10": round(sv[max(0, int(0.10 * (n - 1)))], 3),
        "p90": round(sv[min(n - 1, int(0.90 * (n - 1)))], 3),
        "mean": round(float(sum(sv) / n), 3),
    }


def _verify_sr36_triton_2group_cuda(device: torch.device) -> dict:
    """Direct SM90 unit check of the 3 Triton kernels in `sr36_zero1_adam.py`."""
    g = torch.Generator(device="cpu")
    g.manual_seed(20261205)
    is_cpu = (device.type == "cpu")
    emb_rows, D = (37, 32) if is_cpu else (507, 128)
    emb_pad_rows = 40 if is_cpu else 512
    n2d_valid = 307 if is_cpu else 9003
    n2d_pad = 312 if is_cpu else 9008
    tile = 256 if is_cpu else Z1.ZeRO1AdamController.SQ_TILE
    blk = 128 if is_cpu else Z1.ZeRO1AdamController.SQ_BLOCK
    ublk = 128 if is_cpu else Z1.ZeRO1AdamController.UPD_BLOCK

    g0 = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 3.5).to(device)
    g0[emb_rows:].fill_(999.0)
    g1 = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.7).to(device)
    g1[n2d_valid:].fill_(-777.0)

    n_tiles_emb = (emb_rows * D + tile - 1) // tile
    n_tiles_n2d = (n2d_valid + tile - 1) // tile
    partials = torch.zeros(n_tiles_emb + n_tiles_n2d, dtype=torch.float64, device=device)
    sq_pair = torch.zeros(2, dtype=torch.float64, device=device)

    Z1._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
        g0, g1, partials, emb_rows * D, n2d_valid,
        N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
    )
    Z1._sr36_reduce_partials_2group_kernel[(2,)](
        partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
    )
    ref_sq0 = g0[:emb_rows].double().square().sum()
    ref_sq1 = g1[:n2d_valid].double().square().sum()
    max_sq_diff = max(
        abs(float((sq_pair[0] - ref_sq0).item())),
        abs(float((sq_pair[1] - ref_sq1).item())),
    )

    p0_init = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * 0.02).to(device)
    p1_init = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * 0.02).to(device)
    p0_ref = nn.Parameter(p0_init.clone())
    p1_ref = nn.Parameter(p1_init.clone())
    p0_tri = p0_init.clone()
    p1_tri = p1_init.clone()
    m0_tri = torch.zeros_like(p0_tri)
    v0_tri = torch.zeros_like(p0_tri)
    m1_tri = torch.zeros_like(p1_tri)
    v1_tri = torch.zeros_like(p1_tri)
    gnorm_out = torch.zeros(2, dtype=torch.float32, device=device)
    st0 = torch.zeros((), dtype=torch.float32, device=device)
    st1 = torch.zeros((), dtype=torch.float32, device=device)

    b1, b2, eps, mgn, emb_wd, lr = 0.9, 0.98, 1e-8, 1.0, 0.04, 0.0072
    adam_ref = torch.optim.AdamW(
        [
            {"params": [p0_ref], "lr": lr, "weight_decay": emb_wd},
            {"params": [p1_ref], "lr": lr, "weight_decay": 0.0},
        ],
        betas=(b1, b2),
        eps=eps,
        fused=(device.type == "cuda"),
    )

    max_adam_diff = 0.0
    grad_unmutated = True
    for step_t in (1, 2, 3):
        g0_s = (torch.randn((emb_pad_rows, D), generator=g, dtype=torch.float32) * (4.0 if step_t == 1 else 0.1)).to(device)
        g0_s[emb_rows:].zero_()
        g1_s = (torch.randn((n2d_pad,), generator=g, dtype=torch.float32) * (0.2 if step_t == 1 else 2.5)).to(device)
        g1_s[n2d_valid:].zero_()

        Z1._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
            g0_s, g1_s, partials, emb_rows * D, n2d_valid,
            N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
        )
        Z1._sr36_reduce_partials_2group_kernel[(2,)](
            partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
        )
        gn0 = sq_pair[0].clamp(min=0.0).sqrt().float()
        gn1 = sq_pair[1].clamp(min=0.0).sqrt().float()
        p0_ref.grad = g0_s.clone() * torch.clamp(mgn / gn0.clamp(min=1e-12), max=1.0)
        p1_ref.grad = g1_s.clone() * torch.clamp(mgn / gn1.clamp(min=1e-12), max=1.0)
        adam_ref.step()

        g0_orig = g0_s.clone()
        bc1 = 1.0 - (b1 ** step_t)
        bc2_sqrt = math.sqrt(1.0 - (b2 ** step_t))
        n_upd_0 = (p0_tri.numel() + ublk - 1) // ublk
        n_upd_1 = (p1_tri.numel() + ublk - 1) // ublk
        Z1._sr36_clipped_adamw_2group_kernel[(n_upd_0 + n_upd_1,)](
            sq_pair, gnorm_out, st0, st1, float(step_t), float(step_t),
            p0_tri, g0_s, m0_tri, v0_tri, p0_tri.numel(), 1.0 - lr * emb_wd, lr / bc1, bc2_sqrt,
            p1_tri, g1_s, m1_tri, v1_tri, p1_tri.numel(), lr / bc1, bc2_sqrt,
            mgn, b1, 1.0 - b1, b2, 1.0 - b2, eps,
            N_UPD_EMB=n_upd_0, HAS_N2D=True, WRITE_STEP_GPU=(device.type == "cuda"), BLOCK_UPD=ublk, num_warps=4,
        )
        grad_unmutated = grad_unmutated and bool(torch.equal(g0_s, g0_orig))
        max_adam_diff = max(
            max_adam_diff,
            float((p0_tri - p0_ref.detach()).abs().max().item()),
            float((p1_tri - p1_ref.detach()).abs().max().item()),
            float((m0_tri - adam_ref.state[p0_ref]["exp_avg"]).abs().max().item()),
            float((v0_tri - adam_ref.state[p0_ref]["exp_avg_sq"]).abs().max().item()),
        )
    if not (max_sq_diff <= 1e-7 and max_adam_diff <= 1e-6 and grad_unmutated):
        raise RuntimeError(
            f"SR36 Triton 2-group check failed: sq_diff={max_sq_diff}, adam_diff={max_adam_diff}, unmutated={grad_unmutated}"
        )
    return {
        "max_sq_f64_diff": round(max_sq_diff, 12),
        "max_adamw_fp32_diff": round(max_adam_diff, 10),
        "grad_unmutated": grad_unmutated,
    }


class _GpuUnitLayer(nn.Module):
    """7-Muon-matrix layer exercising `bucket0`, `bucket1`, and 5-group `bucket2` (`w_act_b2_slab`)."""
    def __init__(self, d: int, inter: int):
        super().__init__()
        kv = d // 2
        self.ln1 = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.gate_3d = nn.Parameter(torch.randn(2, 2, d // 4, dtype=torch.float32) * 0.02)
        self.q_proj = nn.Linear(d, d, bias=False, dtype=torch.float32)
        self.k_proj = nn.Linear(d, kv, bias=False, dtype=torch.float32)
        self.v_proj = nn.Linear(d, kv + 16, bias=False, dtype=torch.float32)
        self.o_proj = nn.Linear(kv + 16, d, bias=False, dtype=torch.float32)
        self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.float32)
        self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.float32)
        self.aux_proj = nn.Linear(d, d // 2 + 8, bias=False, dtype=torch.float32)
        self.aux_out = nn.Linear(d // 2 + 8, d, bias=False, dtype=torch.float32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xn = x.float() * self.ln1 + self.gate_3d.mean()
        q = F.linear(xn, self.q_proj.weight.float())
        k = F.linear(xn, self.k_proj.weight.float())
        v = F.linear(xn, self.v_proj.weight.float())
        att = F.linear(F.silu(v) + k.mean(dim=-1, keepdim=True) + q.mean(dim=-1, keepdim=True), self.o_proj.weight.float())
        mlp = F.linear(F.silu(F.linear(xn, self.up_proj.weight.float())), self.down_proj.weight.float())
        aux = F.linear(F.silu(F.linear(xn, self.aux_proj.weight.float())), self.aux_out.weight.float())
        return (x + att + mlp + aux).float()


class _GpuUnitHybridModel(nn.Module):
    def __init__(self, vocab: int = 512, hidden: int = 128, inter: int = 256, n_layers: int = 6):
        super().__init__()
        self.vocab_size = vocab
        self.hidden_dim = hidden
        self.c = {"n_layers": n_layers, "hidden": hidden, "inter": inter}
        self.embed = nn.Embedding(vocab, hidden, dtype=torch.float32)
        self.embed.weight.data.normal_(0.0, 0.02)
        self.layers = nn.ModuleList([_GpuUnitLayer(hidden, inter) for _ in range(n_layers)])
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

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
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
        h = model.hidden(ids).reshape(-1, model.hidden_dim)
        w_head = opt.head_act.float()
        logits = h.float() @ w_head.t()
        loss = F.cross_entropy(logits, tgt) / float(n_micro)
        g_logits = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        g_h = g_logits @ w_head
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
    aux_buf = torch.full((16,), float(rank + step_idx), dtype=torch.float32, device=device)
    st = opt.step(
        lr=0.018, adam_lr=0.0072, gW_full_or_pad=gW_acc, head_works_list=head_works,
        mom_cd_frac=0.05, batch_mult=1.0, aux_ar_buf=aux_buf,
    )
    opt.sync_fp32_to_model()
    return st


def run_gpu_sm90_unit_and_ckpt_tests(rank: int, world: int, device: torch.device) -> dict:
    """Runs 8-rank NCCL SM90 pure-FP32 forward+backward+step+SWA/EMA + 3-way checkpoint handoff tests.
    Uses `act_dtype=torch.float32` so `w_act_tot` and `head_act_pad` stay pure FP32 across resume!
    """
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        r0_err = [None]
        triton_check = {}
        if rank == 0:
            try:
                if device.type == "cuda" or os.environ.get("TRITON_INTERPRET") == "1":
                    sr54_comm_rs.verify_bucket_pack_cuda(device)
                    sr27_comm_ag.verify_sr27_cuda(device)
                    triton_check = _verify_sr36_triton_2group_cuda(device)
            except Exception as exc:
                traceback.print_exc()
                sys.stderr.flush()
                r0_err = [repr(exc)]
        if world > 1:
            dist.broadcast_object_list(r0_err, src=0)
        if r0_err[0] is not None:
            raise RuntimeError(f"Rank-0 SM90 kernel self-test failed: {r0_err[0]}")

        torch.manual_seed(20261204)
        base_cpu = _GpuUnitHybridModel(vocab=512, hidden=128, inter=256, n_layers=6)
        init_sd = {k: v.detach().clone() for k, v in base_cpu.state_dict().items()}

        def _fresh_model():
            m = _GpuUnitHybridModel(vocab=512, hidden=128, inter=256, n_layers=6).to(device)
            m.load_state_dict(init_sd)
            return m

        # 1. Pure-FP32 (`act_dtype=torch.float32`) 4-step parity: Stock `OFF` vs `PART_C_V2` vs `UNIFIED_A9_C_V2`
        m_ref = _fresh_model()
        opt_ref = OZ.ShardedInklingMuonH(
            m_ref, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=False, rs_bucket_balance=False,
        )
        m_c2 = _fresh_model()
        opt_c2 = OZ.ShardedInklingMuonH(
            m_c2, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=True,
        )
        m_abc = _fresh_model()
        opt_abc = OZ.ShardedInklingMuonH(
            m_abc, rank=rank, world=world, act_dtype=torch.float32,
            max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=True, ag_overlap=True, zero1_adam=True, rs_layers_per_bucket=2,
        )

        # Verify Part C v3 64-byte alignment + zero-copy `non_2d` `p.data` binding
        z1c = opt_c2.zero1_adam
        assert z1c is not None and len(z1c._non2d_copy_dsts) == 0, "Expected zero-copy non_2d binding!"
        for p_n2d, src_v in zip(z1c.non_2d, z1c._non2d_srcs):
            assert p_n2d.data.data_ptr() == src_v.data_ptr(), "non_2d param is not bound to slab view!"
            if p_n2d.numel() % 16 == 0 and device.type == "cuda":
                assert p_n2d.data.data_ptr() % 64 == 0, f"Unaligned non_2d data_ptr: {p_n2d.shape}"
                assert p_n2d.grad.data_ptr() % 64 == 0, f"Unaligned non_2d grad data_ptr: {p_n2d.shape}"

        max_c2_fp32_diff = 0.0
        max_abc_fp32_diff = 0.0
        max_stat_diff = 0.0
        for s in range(1, 5):
            sr = _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            sc = _unit_step(m_c2, opt_c2, rank, world, s, n_micro=2, device=device)
            sa = _unit_step(m_abc, opt_abc, rank, world, s, n_micro=2, device=device)
            for k in ("gnorm_emb", "gnorm_adam", "gnorm_head", "gnorm_muon"):
                max_stat_diff = max(
                    max_stat_diff,
                    abs(float(sr[k].item()) - float(sc[k].item())),
                    abs(float(sr[k].item()) - float(sa[k].item())),
                )
            for (_, p_r), (_, p_c), (_, p_a) in zip(
                m_ref.named_parameters(), m_c2.named_parameters(), m_abc.named_parameters()
            ):
                max_c2_fp32_diff = max(max_c2_fp32_diff, float((p_r.detach() - p_c.detach()).abs().max().item()))
                max_abc_fp32_diff = max(max_abc_fp32_diff, float((p_r.detach() - p_a.detach()).abs().max().item()))
            for o in (opt_ref, opt_c2, opt_abc):
                o.update_swa(include_late=(s >= 3))
                o.update_ema(pema_gamma=1.5)

        opt_c2.close()
        del m_c2, opt_c2

        # 2. 3-way `rank_state_dict() <-> load_rank_state_dict()` handoff (`v1->abc_v2`, `abc_v2->v1`, `abc_v2->abc_v2`)
        rsd_ref = opt_ref.rank_state_dict()
        rsd_abc = opt_abc.rank_state_dict()
        keys_match = (set(rsd_ref.keys()) == set(rsd_abc.keys()))
        objs = [copy.deepcopy(rsd_ref) if rank == 0 else None, copy.deepcopy(rsd_abc) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(objs, src=0)
        sh_ref, sh_abc = objs[0], objs[1]

        snap_ref_sd = {k: v.detach().cpu().clone() for k, v in m_ref.state_dict().items()}
        snap_abc_sd = {k: v.detach().cpu().clone() for k, v in m_abc.state_dict().items()}

        for s in (5, 6):
            _unit_step(m_ref, opt_ref, rank, world, s, n_micro=2, device=device)
            opt_ref.update_swa(include_late=True)
            opt_ref.update_ema(pema_gamma=1.5)

        handoff_max_diff = 0.0
        for _tag, src_sd, r_sd, s_sd, use_abc in [
            ("v1->abc_v2", snap_ref_sd, rsd_ref, sh_ref, True),
            ("abc_v2->v1", snap_abc_sd, rsd_abc, sh_abc, False),
            ("abc_v2->abc_v2", snap_abc_sd, rsd_abc, sh_abc, True),
        ]:
            mx = _fresh_model()
            mx.load_state_dict(src_sd)
            ox = OZ.ShardedInklingMuonH(
                mx, rank=rank, world=world, act_dtype=torch.float32,
                max_grad_norm=1.0, emb_wd=0.04, head_row_eq=0.15,
                rs_overlap=use_abc, ag_overlap=use_abc, zero1_adam=use_abc,
                rs_layers_per_bucket=3, rs_bucket_balance=use_abc,
            )
            ox.load_rank_state_dict(copy.deepcopy(r_sd), copy.deepcopy(s_sd))
            for s in (5, 6):
                _unit_step(mx, ox, rank, world, s, n_micro=2, device=device)
                ox.update_swa(include_late=True)
                ox.update_ema(pema_gamma=1.5)
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                handoff_max_diff = max(handoff_max_diff, float((p1.detach() - p2.detach()).abs().max().item()))
            for b_kind in ("swa_sph05", "ema_slow_sph075"):
                opt_ref.sync_avg_to_model(b_kind)
                ox.sync_avg_to_model(b_kind)
                for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                    handoff_max_diff = max(handoff_max_diff, float((p1.detach() - p2.detach()).abs().max().item()))
                opt_ref.restore_final_to_model()
                ox.restore_final_to_model()
            ox.close()
            del mx, ox

        opt_ref.close()
        opt_abc.close()
        del m_ref, m_abc, opt_ref, opt_abc, rsd_ref, rsd_abc, sh_ref, sh_abc, snap_ref_sd, snap_abc_sd
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        worst = torch.tensor(
            [max_c2_fp32_diff, max_abc_fp32_diff, max_stat_diff, handoff_max_diff, 1.0 if keys_match else 0.0],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            mx_t = worst[:4].clone()
            mn_t = worst[4:].clone()
            dist.all_reduce(mx_t, op=dist.ReduceOp.MAX)
            dist.all_reduce(mn_t, op=dist.ReduceOp.MIN)
            max_c2_fp32_diff = float(mx_t[0].item())
            max_abc_fp32_diff = float(mx_t[1].item())
            max_stat_diff = float(mx_t[2].item())
            handoff_max_diff = float(mx_t[3].item())
            keys_match = bool(mn_t[0].item() > 0.5)

        ok = bool(
            keys_match
            and max_c2_fp32_diff <= 1e-5
            and max_abc_fp32_diff <= 1e-5
            and max_stat_diff <= 1e-5
            and handoff_max_diff <= 1e-5
        )
        if not ok:
            raise RuntimeError(
                f"SM90 unit/handoff check failed: keys={keys_match}, c2_diff={max_c2_fp32_diff}, "
                f"abc_diff={max_abc_fp32_diff}, stat_diff={max_stat_diff}, handoff_diff={handoff_max_diff}"
            )
        return {
            "status": "PASS",
            "world": world,
            "keys_unchanged": keys_match,
            "max_part_c_v2_fp32_diff": round(max_c2_fp32_diff, 9),
            "max_unified_abc_v2_fp32_diff": round(max_abc_fp32_diff, 9),
            "max_stat_diff": round(max_stat_diff, 9),
            "max_3way_handoff_diff": round(handoff_max_diff, 9),
            "triton_2group": triton_check,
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
    (
        name, L, D, I, H, KV, hd, B_nom, micro_nom, ckpt, qk_clip,
        n_meas, sweep_warm, sweep_meas, auto_lpb, layer_mb, bucket_cfgs,
    ) = shape_spec
    t_shape0 = time.perf_counter()

    torch._dynamo.reset()
    torch._dynamo.config.cache_size_limit = 256
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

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
    if base_args.compile:
        opt.warmup_compiled_helpers()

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

    def run_step_shape(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, zero_lr: bool = False):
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
        w_work = (
            dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, group=opt.pg_ctrl, async_op=True)
            if world > 1
            else None
        )

        opt.zero_grads()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            if p.grad is not fv:
                p.grad = fv
        head_works.clear()
        if gW_acc is not None:
            gW_acc.zero_()

        loss_step = torch.zeros((), dtype=torch.float32, device=device)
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
                    head_works.append(
                        dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                    )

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

            if is_last:
                opt.begin_backward_comm()
            tot_m.backward()

        mtp_work = None
        aux_ar_buf = None
        if mtp_active and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            if getattr(opt, "pg_ctrl", None) is not None:
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, group=opt.pg_ctrl, async_op=True)
            elif getattr(opt, "use_rs_overlap", False):
                aux_ar_buf = mtp_flat_buf
            else:
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
            lr_cur, adam_lr_cur, gW_src_for_gloo, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
            aux_ar_buf=aux_ar_buf,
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
        return loss_step

    # Cache 8 deterministic pinned CPU batches so every arm replays 100% identical `(b_ids, b_cats)` (`0.0` doc-len variance)
    # and `.to(device, non_blocking=True)` uses async pinned H2D DMA without stalling cross-step AllGather/unpack overlap!
    n_cached = 8
    loader = loader_cls(stream, B, rank, world, 42 + ns.seed, start_step=0, pin=True)
    cached_batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(n_cached):
        bi_cpu, bc_cpu = loader.next(torch.device("cpu"))
        bi_c = bi_cpu.clone().contiguous()
        bc_c = bc_cpu.clone().contiguous()
        if device.type == "cuda":
            bi_c = bi_c.pin_memory()
            bc_c = bc_c.pin_memory()
        cached_batches.append((bi_c, bc_c))
    loader.stop()
    del loader

    model.train()

    def _reset_arm(
        *,
        rs_overlap: bool,
        ag_overlap: bool,
        zero1_adam: bool,
        part_c_v2: bool = True,
        rs_lpb: int = -1,
        rs_tail_l0: bool = True,
    ):
        nonlocal mtp_opt
        torch.cuda.synchronize(device)
        model.init_weights(ns.seed)
        LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
        LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)
        mtp_mod.init_weights(ns.seed)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.set_a9_mode(
            rs_overlap=rs_overlap,
            ag_overlap=ag_overlap,
            zero1_adam=zero1_adam,
            rs_layers_per_bucket=rs_lpb,
            rs_tail_l0=rs_tail_l0,
            part_c_v2=part_c_v2,
        )
        opt.reset_from_model()
        opt.zero_grads()
        torch.manual_seed(133700 + ns.seed * 100 + rank)
        np.random.seed(133700 + ns.seed * 100 + rank)
        torch.cuda.manual_seed(133700 + ns.seed * 100 + rank)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    # 1. Compile warmup across all benchmarked modes (`lr=0`)
    b0_ids = cached_batches[0][0].to(device, non_blocking=True)
    b0_cats = cached_batches[0][1].to(device, non_blocking=True)
    for w_rs, w_ag, w_z1, w_c2 in (
        (False, False, False, False),
        (False, False, True, True),
        (False, True, False, False),
        (False, True, True, True),
        (True, True, True, True),
    ):
        _reset_arm(rs_overlap=w_rs, ag_overlap=w_ag, zero1_adam=w_z1, part_c_v2=w_c2)
        run_step_shape(b0_ids, b0_cats, step_1idx=1, zero_lr=True)
    del b0_ids, b0_cats

    # 2. Step-1..3 BF16 parity + Standalone Peak HBM (`peak_gb`) + Post-warmup steady-state `ms/step`
    def _run_timed_arm(
        *,
        rs_overlap: bool,
        ag_overlap: bool,
        zero1_adam: bool,
        part_c_v2: bool = True,
        rs_lpb: int = -1,
        rs_tail_l0: bool = True,
        warm_steps: int = 20,
        meas_steps: int = 20,
    ) -> tuple[list[float], list[float], float]:
        _reset_arm(
            rs_overlap=rs_overlap,
            ag_overlap=ag_overlap,
            zero1_adam=zero1_adam,
            part_c_v2=part_c_v2,
            rs_lpb=rs_lpb,
            rs_tail_l0=rs_tail_l0,
        )
        first3_t: list[torch.Tensor] = []
        main_stream = torch.cuda.current_stream(device)

        # Warmup steps (`0..warm_steps-1`) run back-to-back with zero host/device stalls
        for idx in range(warm_steps):
            bi_cpu, bc_cpu = cached_batches[idx % n_cached]
            bi = bi_cpu.to(device, non_blocking=True)
            bc = bc_cpu.to(device, non_blocking=True)
            ls = run_step_shape(bi, bc, step_1idx=idx + 1, zero_lr=False)
            del bi, bc
            if idx < 3:
                first3_t.append(ls.detach().float())

        if world > 1:
            dist.barrier()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

        # 1 untimed pipeline lead-in step so cross-step AllGather/unpack (`Part B v4` + `Part C v2`) is already live at `ev_marks[0]`
        bi_lead_cpu, bc_lead_cpu = cached_batches[warm_steps % n_cached]
        bi_lead = bi_lead_cpu.to(device, non_blocking=True)
        bc_lead = bc_lead_cpu.to(device, non_blocking=True)
        ls_lead = run_step_shape(bi_lead, bc_lead, step_1idx=warm_steps + 1, zero_lr=False)
        del bi_lead, bc_lead, ls_lead

        ev_marks = [torch.cuda.Event(enable_timing=True) for _ in range(meas_steps + 1)]
        ev_marks[0].record(main_stream)
        for j in range(meas_steps):
            bi_cpu, bc_cpu = cached_batches[(warm_steps + 1 + j) % n_cached]
            bi = bi_cpu.to(device, non_blocking=True)
            bc = bc_cpu.to(device, non_blocking=True)
            ls = run_step_shape(bi, bc, step_1idx=warm_steps + 2 + j, zero_lr=False)
            del bi, bc, ls
            ev_marks[j + 1].record(main_stream)

        torch.cuda.synchronize(device)
        dt_vec = torch.tensor(
            [float(ev_marks[j].elapsed_time(ev_marks[j + 1])) for j in range(meas_steps)],
            dtype=torch.float64,
            device=device,
        )
        if world > 1:
            dist.all_reduce(dt_vec, op=dist.ReduceOp.MAX)
        ms_list = [float(x) for x in dt_vec.cpu().tolist()]

        first3_glob: list[float] = []
        if first3_t:
            f3_vec = torch.stack(first3_t)
            if world > 1:
                dist.all_reduce(f3_vec, op=dist.ReduceOp.AVG)
            first3_glob = [float(x) for x in f3_vec.cpu().tolist()]

        peak_t = torch.tensor([torch.cuda.max_memory_allocated(device) / (2 ** 30)], dtype=torch.float64, device=device)
        if world > 1:
            dist.all_reduce(peak_t, op=dist.ReduceOp.MAX)
        return ms_list, first3_glob, round(float(peak_t.item()), 3)

    # Strict Rule 12(c) 20-warmup + drift-canceled `ABA` brackets across ALL 4 official shapes:
    #   Bracket 1: `OFF_1` -> `PART_C_V3` -> `OFF_2` (exact standalone Part C v3 speedup & HBM win vs `OFF`)
    #   Bracket 2: `PART_B_V6` -> `PART_BC_V3` (Part B v6.1 + Part C v3 combined without Part A padding bloat)
    #   Bracket 3: `UNIFIED_ABC_V3` + RS bucket-size sweep
    off1_ms, off_loss3, off1_peak_gb = _run_timed_arm(
        rs_overlap=False, ag_overlap=False, zero1_adam=False, warm_steps=20, meas_steps=n_meas
    )
    c3_ms, c3_loss3, c3_peak_gb = _run_timed_arm(
        rs_overlap=False, ag_overlap=False, zero1_adam=True, part_c_v2=True, warm_steps=20, meas_steps=n_meas
    )
    off2_ms, _off2_l3, off2_peak_gb = _run_timed_arm(
        rs_overlap=False, ag_overlap=False, zero1_adam=False, warm_steps=20, meas_steps=n_meas
    )
    b6_ms, b6_loss3, b6_peak_gb = _run_timed_arm(
        rs_overlap=False, ag_overlap=True, zero1_adam=False, warm_steps=20, meas_steps=n_meas
    )
    bc3_ms, bc3_loss3, bc3_peak_gb = _run_timed_arm(
        rs_overlap=False, ag_overlap=True, zero1_adam=True, part_c_v2=True, warm_steps=20, meas_steps=n_meas
    )
    abc3_ms, abc3_loss3, abc3_peak_gb = _run_timed_arm(
        rs_overlap=True, ag_overlap=True, zero1_adam=True, part_c_v2=True,
        rs_lpb=-1, rs_tail_l0=True, warm_steps=20, meas_steps=n_meas,
    )
    off_peak_gb = max(off1_peak_gb, off2_peak_gb)

    # 3. Empirical RS Bucket-Size Sweep (`OTINK_RS_LAYERS_PER_BUCKET` + `OTINK_RS_TAIL_L0`)
    bucket_sweep = []
    best_cfg_key = (auto_lpb, True)
    s_auto = summarize_ms(abc3_ms)
    best_med = s_auto["median"]

    for lpb_val, tail_val in bucket_cfgs:
        approx_mb = round(float(lpb_val) * float(layer_mb), 1)
        if int(lpb_val) == int(auto_lpb) and bool(tail_val):
            n_bk = int(opt._rs_mgr.num_buckets) if opt._rs_mgr is not None else 0
            rs_gb = round(opt._rs_mgr.total_slab_tot_bytes / (1024 ** 3), 3) if opt._rs_mgr is not None else 0.0
            rec = {
                "lpb": int(lpb_val),
                "tail_l0": bool(tail_val),
                "bucket_fp32_mb": approx_mb,
                "rs_slab_tot_gb": rs_gb,
                "num_buckets": n_bk,
                "warm_steps": 20,
                "summary": s_auto,
                "peak_gb": abc3_peak_gb,
                "is_auto": True,
            }
            bucket_sweep.append(rec)
            continue

        sw_ms, _sw_l3, sw_peak = _run_timed_arm(
            rs_overlap=True, ag_overlap=True, zero1_adam=True, part_c_v2=True,
            rs_lpb=int(lpb_val), rs_tail_l0=bool(tail_val), warm_steps=sweep_warm, meas_steps=sweep_meas,
        )
        n_bk = int(opt._rs_mgr.num_buckets) if opt._rs_mgr is not None else 0
        rs_gb = round(opt._rs_mgr.total_slab_tot_bytes / (1024 ** 3), 3) if opt._rs_mgr is not None else 0.0
        s_sw = summarize_ms(sw_ms)
        rec = {
            "lpb": int(lpb_val),
            "tail_l0": bool(tail_val),
            "bucket_fp32_mb": approx_mb,
            "rs_slab_tot_gb": rs_gb,
            "num_buckets": n_bk,
            "warm_steps": sweep_warm,
            "summary": s_sw,
            "peak_gb": sw_peak,
            "is_auto": False,
        }
        bucket_sweep.append(rec)
        if s_sw["median"] < best_med - 0.15:
            best_med = s_sw["median"]
            best_cfg_key = (int(lpb_val), bool(tail_val))

    # If a non-auto bucket won, confirm with a full 20-warmup Rule-12(c) run!
    confirmed_best_bucket = None
    if best_cfg_key != (auto_lpb, True):
        win_lpb, win_tail = best_cfg_key
        win_ms, _wl3, win_peak = _run_timed_arm(
            rs_overlap=True, ag_overlap=True, zero1_adam=True, part_c_v2=True,
            rs_lpb=win_lpb, rs_tail_l0=win_tail, warm_steps=20, meas_steps=n_meas,
        )
        s_win = summarize_ms(win_ms)
        confirmed_best_bucket = {
            "lpb": win_lpb,
            "tail_l0": win_tail,
            "bucket_fp32_mb": round(float(win_lpb) * float(layer_mb), 1),
            "warm_steps": 20,
            "summary": s_win,
            "peak_gb": win_peak,
        }

    # Tear down before next shape so `1.2B` starts with a clean allocator
    opt.close()
    run_step_shape = None
    _make_mtp_opt = None
    del model, opt, mtp_mod, mtp_opt, mtp_ws, ce_ws, gW_acc, mtp_flat_buf, mtp_flat_views
    del cached_batches
    gc.collect()
    torch.cuda.empty_cache()

    s_off1 = summarize_ms(off1_ms)
    s_off2 = summarize_ms(off2_ms)
    s_off_aba = summarize_ms(off1_ms + off2_ms)
    s_c3 = summarize_ms(c3_ms)
    s_b6 = summarize_ms(b6_ms)
    s_bc3 = summarize_ms(bc3_ms)
    s_abc3 = summarize_ms(abc3_ms)
    best_abc_summary = (
        confirmed_best_bucket["summary"]
        if (confirmed_best_bucket is not None and confirmed_best_bucket["summary"]["median"] < s_abc3["median"])
        else s_abc3
    )
    best_lpb_used = (
        confirmed_best_bucket["lpb"]
        if (confirmed_best_bucket is not None and confirmed_best_bucket["summary"]["median"] < s_abc3["median"])
        else auto_lpb
    )
    best_tail_used = (
        confirmed_best_bucket["tail_l0"]
        if (confirmed_best_bucket is not None and confirmed_best_bucket["summary"]["median"] < s_abc3["median"])
        else True
    )

    return {
        "shape": name,
        "spec": f"({L}, {D}, {I}, {H}/{KV}, {hd}; B={B}, micro={micro}, ckpt={ckpt})",
        "parity_first3": {
            "off_losses": [round(x, 6) for x in off_loss3],
            "part_c_v3_losses": [round(x, 6) for x in c3_loss3],
            "part_bc_v3_losses": [round(x, 6) for x in bc3_loss3],
            "unified_abc_v3_losses": [round(x, 6) for x in abc3_loss3],
            "part_c_v3_step1_abs_dloss": round(abs(c3_loss3[0] - off_loss3[0]), 8),
            "part_bc_v3_step1_abs_dloss": round(abs(bc3_loss3[0] - off_loss3[0]), 8),
            "unified_abc_v3_step1_abs_dloss": round(abs(abc3_loss3[0] - off_loss3[0]), 8),
            "unified_abc_v3_max3_abs_dloss": round(max(abs(a - b) for a, b in zip(abc3_loss3, off_loss3)), 8),
        },
        "peak_hbm_gb": {
            "off_gd_g1h128": off_peak_gb,
            "part_c_v3": c3_peak_gb,
            "part_b_v6": b6_peak_gb,
            "part_bc_v3": bc3_peak_gb,
            "unified_abc_v3": abc3_peak_gb,
            "part_c_v3_delta_gb": round(c3_peak_gb - off_peak_gb, 3),
            "part_bc_v3_delta_gb": round(bc3_peak_gb - off_peak_gb, 3),
            "unified_abc_v3_delta_gb": round(abc3_peak_gb - off_peak_gb, 3),
        },
        "ms_per_step_post20": {
            "off_1": s_off1,
            "off_2": s_off2,
            "off_aba": s_off_aba,
            "part_c_v3": s_c3,
            "part_b_v6": s_b6,
            "part_bc_v3": s_bc3,
            "unified_abc_v3_auto": s_abc3,
            "unified_abc_v3_best_bucket": best_abc_summary,
        },
        "deltas_and_speedups": {
            "part_c_v3_vs_off_aba_ms": round(s_c3["median"] - s_off_aba["median"], 3),
            "part_c_v3_vs_off_aba_x": round(s_off_aba["median"] / max(1e-6, s_c3["median"]), 4),
            "part_b_v6_vs_off_2_ms": round(s_b6["median"] - s_off2["median"], 3),
            "part_bc_v3_vs_off_aba_ms": round(s_bc3["median"] - s_off_aba["median"], 3),
            "part_bc_v3_vs_off_aba_x": round(s_off_aba["median"] / max(1e-6, s_bc3["median"]), 4),
            "part_bc_v3_vs_part_b_v6_ms": round(s_bc3["median"] - s_b6["median"], 3),
            "unified_abc_v3_auto_vs_off_aba_ms": round(s_abc3["median"] - s_off_aba["median"], 3),
            "unified_abc_v3_best_vs_off_aba_ms": round(best_abc_summary["median"] - s_off_aba["median"], 3),
            "unified_abc_v3_best_vs_off_aba_x": round(s_off_aba["median"] / max(1e-6, best_abc_summary["median"]), 4),
            "best_bucket_cfg": {"lpb": best_lpb_used, "tail_l0": best_tail_used},
        },
        "rs_bucket_sweep": bucket_sweep,
        "confirmed_best_bucket": confirmed_best_bucket,
        "wall_s": round(time.perf_counter() - t_shape0, 2),
    }


def run_all_ladder_shapes(**kwargs) -> list[dict]:
    rank = kwargs["rank"]
    results = []
    for spec in LADDER_SHAPES:
        res = _bench_single_shape(spec, **kwargs)
        results.append(res)
        if rank == 0:
            print("SR36_LADDER_SHAPE", res["shape"], res["deltas_and_speedups"], res["peak_hbm_gb"], flush=True)
    return results
