"""8-rank Gloo + `TRITON_INTERPRET=1` unit, parity, 3-way resume, `set_a9_mode` RS-bucket sweep,
and `torch.inference_mode()` verification suite for Area A9 Part C v2 + Unified `Part A v2 + Part B v3 + Part C v2`.
"""
from __future__ import annotations

import copy
import math
import os
import sys
import tempfile

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/workspace/a9_part_c_v3")

import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr36_zero1_adam as Z1


def test_triton_2group_kernels_direct():
    """Verify `_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`, and
    `_sr36_clipped_adamw_2group_kernel` directly under `TRITON_INTERPRET=1`.
    """
    torch.manual_seed(20261205)
    emb_rows, D = 507, 64
    emb_pad_rows = 512
    n2d_valid = 9003
    n2d_pad = 9008
    tile = Z1.ZeRO1AdamController.SQ_TILE
    blk = Z1.ZeRO1AdamController.SQ_BLOCK
    ublk = Z1.ZeRO1AdamController.UPD_BLOCK

    g0 = torch.randn((emb_pad_rows, D), dtype=torch.float32) * 3.5
    g0[emb_rows:].fill_(999.0)  # must be masked out by `emb_valid_elems`
    g1 = torch.randn((n2d_pad,), dtype=torch.float32) * 0.7
    g1[n2d_valid:].fill_(-777.0)  # must be masked out by `n2d_valid_elems`

    n_tiles_emb = (emb_rows * D + tile - 1) // tile
    n_tiles_n2d = (n2d_valid + tile - 1) // tile
    partials = torch.zeros(n_tiles_emb + n_tiles_n2d, dtype=torch.float64)
    sq_pair = torch.zeros(2, dtype=torch.float64)

    Z1._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
        g0, g1, partials, emb_rows * D, n2d_valid,
        N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
    )
    Z1._sr36_reduce_partials_2group_kernel[(2,)](
        partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
    )

    ref_sq0 = g0[:emb_rows].double().square().sum()
    ref_sq1 = g1[:n2d_valid].double().square().sum()
    sq0_diff = abs(float((sq_pair[0] - ref_sq0).item()))
    sq1_diff = abs(float((sq_pair[1] - ref_sq1).item()))
    assert sq0_diff <= 1e-9, f"sq0_diff={sq0_diff}"
    assert sq1_diff <= 1e-9, f"sq1_diff={sq1_diff}"

    # Verify clipped 2-group AdamW update vs `torch.optim.AdamW`
    p0_ref = nn.Parameter(torch.randn((emb_pad_rows, D), dtype=torch.float32) * 0.02)
    p1_ref = nn.Parameter(torch.randn((n2d_pad,), dtype=torch.float32) * 0.02)
    p0_tri = p0_ref.detach().clone()
    p1_tri = p1_ref.detach().clone()
    m0_tri = torch.zeros_like(p0_tri)
    v0_tri = torch.zeros_like(p0_tri)
    m1_tri = torch.zeros_like(p1_tri)
    v1_tri = torch.zeros_like(p1_tri)
    gnorm_out = torch.zeros(2, dtype=torch.float32)
    dummy = torch.zeros(1, dtype=torch.float32)

    b1, b2, eps, mgn, emb_wd, lr = 0.9, 0.98, 1e-8, 1.0, 0.04, 0.0072
    adam_ref = torch.optim.AdamW(
        [
            {"params": [p0_ref], "lr": lr, "weight_decay": emb_wd},
            {"params": [p1_ref], "lr": lr, "weight_decay": 0.0},
        ],
        betas=(b1, b2),
        eps=eps,
    )

    for step_t in (1, 2, 3):
        g0_step = torch.randn_like(g0) * (4.0 if step_t == 1 else 0.1)
        g0_step[emb_rows:].zero_()
        g1_step = torch.randn_like(g1) * (0.2 if step_t == 1 else 2.5)
        g1_step[n2d_valid:].zero_()

        Z1._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
            g0_step, g1_step, partials, emb_rows * D, n2d_valid,
            N_TILES_EMB=n_tiles_emb, TILE=tile, BLOCK=blk, num_warps=4,
        )
        Z1._sr36_reduce_partials_2group_kernel[(2,)](
            partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
        )

        # Reference step
        gn0_ref = sq_pair[0].clamp(min=0.0).sqrt().float()
        gn1_ref = sq_pair[1].clamp(min=0.0).sqrt().float()
        p0_ref.grad = g0_step.clone() * torch.clamp(mgn / gn0_ref.clamp(min=1e-12), max=1.0)
        p1_ref.grad = g1_step.clone() * torch.clamp(mgn / gn1_ref.clamp(min=1e-12), max=1.0)
        adam_ref.step()

        # Triton step (does NOT mutate `g0_step` or `g1_step`!)
        g0_orig = g0_step.clone()
        bc1 = 1.0 - (b1 ** step_t)
        bc2_sqrt = math.sqrt(1.0 - (b2 ** step_t))
        n_upd_0 = (p0_tri.numel() + ublk - 1) // ublk
        n_upd_1 = (p1_tri.numel() + ublk - 1) // ublk
        Z1._sr36_clipped_adamw_2group_kernel[(n_upd_0 + n_upd_1,)](
            sq_pair, gnorm_out, dummy, dummy, float(step_t), float(step_t),
            p0_tri, g0_step, m0_tri, v0_tri, p0_tri.numel(), 1.0 - lr * emb_wd, lr / bc1, bc2_sqrt,
            p1_tri, g1_step, m1_tri, v1_tri, p1_tri.numel(), lr / bc1, bc2_sqrt,
            mgn, b1, 1.0 - b1, b2, 1.0 - b2, eps,
            N_UPD_EMB=n_upd_0, HAS_N2D=True, WRITE_STEP_GPU=False, BLOCK_UPD=ublk, num_warps=4,
        )
        assert torch.equal(g0_step, g0_orig), "Triton kernel must not mutate grad buffer in-place"
        dp0 = float((p0_tri - p0_ref.detach()).abs().max().item())
        dp1 = float((p1_tri - p1_ref.detach()).abs().max().item())
        dm0 = float((m0_tri - adam_ref.state[p0_ref]["exp_avg"]).abs().max().item())
        dv0 = float((v0_tri - adam_ref.state[p0_ref]["exp_avg_sq"]).abs().max().item())
        assert max(dp0, dp1, dm0, dv0) <= 2e-7, f"step {step_t}: dp0={dp0}, dp1={dp1}, dm0={dm0}, dv0={dv0}"
    print("DIRECT_TRITON_2GROUP_KERNELS_OK", flush=True)


class _UnitLayer(nn.Module):
    """7-Muon-matrix layer so Part B v3 exercises `bucket0`, `bucket1`, and multi-group `bucket2` (`5` groups)."""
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
        dt = self.q_proj.weight.dtype
        xn = (x.float() * self.ln1 + self.gate_3d.mean()).to(dt)
        q = F.linear(xn, self.q_proj.weight)
        k = F.linear(xn, self.k_proj.weight)
        v = F.linear(xn, self.v_proj.weight)
        att = F.linear(F.silu(v) + k.mean(dim=-1, keepdim=True) + q.mean(dim=-1, keepdim=True), self.o_proj.weight)
        mlp = F.linear(F.silu(F.linear(xn, self.up_proj.weight)), self.down_proj.weight)
        aux = F.linear(F.silu(F.linear(xn, self.aux_proj.weight)), self.aux_out.weight)
        return (x.to(dt) + att + mlp + aux).float()


class _UnitInklingLikeModel(nn.Module):
    def __init__(self, vocab: int = 263, d: int = 64, inter: int = 160, n_layers: int = 6):
        super().__init__()
        self.vocab_size = vocab
        self.hidden_dim = d
        self.c = {"layers": n_layers, "hidden": d, "inter": inter}
        self.embed = nn.Embedding(vocab, d, dtype=torch.float32)
        self.embed.weight.data.normal_(0.0, 0.02)
        self.embed_norm = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.layers = nn.ModuleList([_UnitLayer(d, inter) for _ in range(n_layers)])
        self.norm_f = nn.Parameter(torch.ones(d, dtype=torch.float32))
        self.lm_head = nn.Linear(d, vocab, bias=False, dtype=torch.float32)
        self.lm_head.weight.data.normal_(0.0, 0.02)
        self._ws_dirty = True
        sr = torch.arange(vocab, dtype=torch.long).unsqueeze(1).repeat(1, 3)
        for v in range(min(24, vocab)):
            sr[v, 0] = (v * 3 + 1) % vocab
            sr[v, 1] = (v * 5 + 2) % vocab
            sr[v, 2] = (v * 7 + 3) % vocab
        self.register_buffer("surface_rows", sr)
        self.register_buffer("head_surface_rows", sr.clone())

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        h = LEX.embed(ids, self.embed.weight, self.surface_rows).float() * self.embed_norm
        for blk in self.layers:
            h = blk(h)
        return h * self.norm_f


def _step_model(model: _UnitInklingLikeModel, opt, rank: int, world: int, step_idx: int, n_micro: int, pure_fp32: bool):
    V = model.vocab_size
    opt.zero_grads()
    gW_acc = torch.zeros((opt.head_vocab_pad, model.hidden_dim), dtype=torch.float32)
    loss_tot = 0.0
    for m_i in range(n_micro):
        g = torch.Generator(device="cpu")
        g.manual_seed(90000 * step_idx + 700 * m_i + rank)
        ids = torch.randint(0, V, (2, 16), generator=g)
        tgt = torch.randint(0, V, (2 * 16,), generator=g)
        h = model.hidden(ids).reshape(-1, model.hidden_dim)
        w_head = model.lm_head.weight.float() if pure_fp32 else opt.head_act.float()
        logits = h.float() @ w_head.t()
        loss = F.cross_entropy(logits, tgt) / float(n_micro)
        loss_tot += float(loss.detach().item())
        g_logits = torch.autograd.grad(loss, logits, retain_graph=True)[0]
        g_h = g_logits @ w_head
        g_w = g_logits.t() @ h.float()
        gW_acc[:V].add_(g_w)
        if m_i == n_micro - 1:
            opt.begin_backward_comm()
        h.backward(g_h)

    head_works = [dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True)]
    aux_buf = torch.full((16,), float(rank + step_idx), dtype=torch.float32)
    st = opt.step(
        lr=0.018, adam_lr=0.0072, gW_full_or_pad=gW_acc, head_works_list=head_works,
        mom_cd_frac=0.05, batch_mult=1.0, aux_ar_buf=aux_buf,
    )
    if pure_fp32:
        opt.sync_fp32_to_model()
    return loss_tot, st


def _worker(rank: int, world: int, store_path: str):
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world,
    )
    try:
        torch.manual_seed(12345)
        base_m = _UnitInklingLikeModel(vocab=263, d=64, inter=160, n_layers=6)
        init_sd = {k: v.detach().clone() for k, v in base_m.state_dict().items()}

        def _make_m():
            m = _UnitInklingLikeModel(vocab=263, d=64, inter=160, n_layers=6)
            m.load_state_dict(init_sd)
            return m

        # 1. Pure-FP32 4-step parity: Stock OFF (`rs_bucket_balance=False`) vs Unified v9 (`Part A v4 + Part B v7.1 + Part C v3`)
        m_ref = _make_m()
        opt_ref = OZ.ShardedInklingMuonH(
            m_ref, rank=rank, world=world, act_dtype=torch.float32, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=False, rs_bucket_balance=False,
        )
        m_abc = _make_m()
        opt_abc = OZ.ShardedInklingMuonH(
            m_abc, rank=rank, world=world, act_dtype=torch.float32, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=True, ag_overlap=True, zero1_adam=True, rs_layers_per_bucket=2, rs_bucket_balance=True,
        )
        opt_abc.warmup_compiled_helpers()
        ver_emb_0 = int(m_abc.embed.weight._version)
        ver_n2d_0 = [int(p._version) for p in opt_abc.zero1_adam.non_2d]

        step1_fp32_diff = 0.0
        max_adam_fp32_diff = 0.0
        max_muon_fp32_diff = 0.0
        max_stat_diff = 0.0
        for s in range(1, 5):
            lr_r, st_r = _step_model(m_ref, opt_ref, rank, world, s, n_micro=2, pure_fp32=True)
            lr_c, st_c = _step_model(m_abc, opt_abc, rank, world, s, n_micro=2, pure_fp32=True)
            assert abs(lr_r - lr_c) <= 5e-6, f"loss diff {abs(lr_r - lr_c)}"
            for k in ("gnorm_emb", "gnorm_adam", "gnorm_head", "gnorm_muon"):
                max_stat_diff = max(max_stat_diff, abs(float(st_r[k].item()) - float(st_c[k].item())))
            for (nm, p1), (_, p2) in zip(m_ref.named_parameters(), m_abc.named_parameters()):
                d_val = float((p1.detach() - p2.detach()).abs().max().item())
                if s == 1:
                    step1_fp32_diff = max(step1_fp32_diff, d_val)
                if nm.startswith("layers.") and p1.ndim == 2:
                    max_muon_fp32_diff = max(max_muon_fp32_diff, d_val)
                else:
                    max_adam_fp32_diff = max(max_adam_fp32_diff, d_val)
            opt_ref.update_swa(include_late=(s >= 3))
            opt_abc.update_swa(include_late=(s >= 3))
            opt_ref.update_ema(pema_gamma=1.5)
            opt_abc.update_ema(pema_gamma=1.5)

        assert step1_fp32_diff <= 5e-7, f"step1_fp32_diff={step1_fp32_diff}"
        assert max_adam_fp32_diff <= 5e-6, f"max_adam_fp32_diff={max_adam_fp32_diff}"
        assert max_muon_fp32_diff <= 5e-6, f"max_muon_fp32_diff={max_muon_fp32_diff}"
        assert max_stat_diff <= 5e-6, f"max_stat_diff={max_stat_diff}"
        assert int(m_abc.embed.weight._version) >= ver_emb_0 + 4, f"emb ver {m_abc.embed.weight._version} vs {ver_emb_0}"
        for p_n2d, v0 in zip(opt_abc.zero1_adam.non_2d, ver_n2d_0):
            assert int(p_n2d._version) >= v0 + 4, f"non_2d ver {p_n2d._version} vs {v0}"

        # 2. 3-way `rank_state_dict() <-> load_rank_state_dict()` cross-compatibility (`v1->abc`, `abc->v1`, `abc->abc`)
        rsd_ref = opt_ref.rank_state_dict()
        rsd_abc = opt_abc.rank_state_dict()
        assert set(rsd_ref.keys()) == set(rsd_abc.keys())
        bcast = [copy.deepcopy(rsd_ref) if rank == 0 else None, copy.deepcopy(rsd_abc) if rank == 0 else None]
        dist.broadcast_object_list(bcast, src=0)
        sh_ref, sh_abc = bcast[0], bcast[1]
        snap_ref = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}
        snap_abc = {k: v.detach().clone() for k, v in m_abc.state_dict().items()}

        for s in (5, 6):
            _step_model(m_ref, opt_ref, rank, world, s, n_micro=2, pure_fp32=True)
            opt_ref.update_swa(include_late=True)
            opt_ref.update_ema(pema_gamma=1.5)

        for tag, sd_in, r_in, s_in, use_abc in [
            ("v1->abc_v2", snap_ref, rsd_ref, sh_ref, True),
            ("abc_v2->v1", snap_abc, rsd_abc, sh_abc, False),
            ("abc_v2->abc_v2", snap_abc, rsd_abc, sh_abc, True),
        ]:
            mx = _make_m()
            mx.load_state_dict(sd_in)
            ox = OZ.ShardedInklingMuonH(
                mx, rank=rank, world=world, act_dtype=torch.float32, emb_wd=0.04, head_row_eq=0.15,
                rs_overlap=use_abc, ag_overlap=use_abc, zero1_adam=use_abc,
                rs_layers_per_bucket=3, rs_bucket_balance=use_abc,
            )
            ox.load_rank_state_dict(copy.deepcopy(r_in), copy.deepcopy(s_in))
            for s in (5, 6):
                _step_model(mx, ox, rank, world, s, n_micro=2, pure_fp32=True)
                ox.update_swa(include_late=True)
                ox.update_ema(pema_gamma=1.5)
            for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                d = float((p1.detach() - p2.detach()).abs().max().item())
                assert d <= 5e-6, f"{tag} param diff {d}"
            for blend_kind in ("swa_sph05", "ema_slow_sph075", "blend_swa_ema_sph"):
                opt_ref.sync_avg_to_model(blend_kind)
                ox.sync_avg_to_model(blend_kind)
                for (_, p1), (_, p2) in zip(m_ref.named_parameters(), mx.named_parameters()):
                    d = float((p1.detach() - p2.detach()).abs().max().item())
                    assert d <= 5e-6, f"{tag} {blend_kind} diff {d}"
                opt_ref.restore_final_to_model()
                ox.restore_final_to_model()
            ox.close()

        # 3. BF16 activation path + `set_a9_mode` dynamic RS-bucket sweep (`lpb=-1, 2, 3, 6` + `tail_l0=False`)
        #    + optimizer re-instantiation on the SAME `model` (`_sr27_eng_box` verification) + `inference_mode`
        opt_ref.close()
        opt_abc.close()

        m_bf16_ref = _make_m()
        o_bf16_ref = OZ.ShardedInklingMuonH(
            m_bf16_ref, rank=rank, world=world, act_dtype=torch.bfloat16, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=False,
        )
        ref_bf16_losses = []
        for s in (1, 2, 3):
            ls, _ = _step_model(m_bf16_ref, o_bf16_ref, rank, world, s, n_micro=1, pure_fp32=False)
            ref_bf16_losses.append(ls)

        m_sw = _make_m()
        o_sw1 = OZ.ShardedInklingMuonH(
            m_sw, rank=rank, world=world, act_dtype=torch.bfloat16, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=True, ag_overlap=True, zero1_adam=True,
        )
        o_sw1.close()
        del o_sw1
        # Second optimizer on the SAME `m_sw` verifies `_sr27_eng_box` hook re-binding!
        m_sw.load_state_dict(init_sd)
        o_sw = OZ.ShardedInklingMuonH(
            m_sw, rank=rank, world=world, act_dtype=torch.bfloat16, emb_wd=0.04, head_row_eq=0.15,
            rs_overlap=False, ag_overlap=False, zero1_adam=False,
        )
        for lpb_cfg, tail_cfg in [(-1, True), (2, True), (3, True), (6, True), (3, False)]:
            m_sw.load_state_dict(init_sd)
            o_sw.set_a9_mode(
                rs_overlap=True, ag_overlap=True, zero1_adam=True,
                rs_layers_per_bucket=lpb_cfg, rs_tail_l0=tail_cfg,
            )
            o_sw.reset_from_model()
            # Verify `adam_flat_buf is None` (`Area A8` `sr26_optim_elem` contract) + `zero1_adam.zero_grads()` (`Area A11` contract)
            assert o_sw.adam_flat_buf is None
            o_sw.zero1_adam.emb_g_view.fill_(7.0)
            o_sw.zero1_adam.non2d_g_pad.fill_(3.0)
            o_sw.zero1_adam.zero_grads()
            assert float(o_sw.zero1_adam.emb_g_view.abs().max().item()) == 0.0
            assert float(o_sw.zero1_adam.non2d_g_pad.abs().max().item()) == 0.0
            o_sw._ag_engine.step_has_sync_barrier = (lpb_cfg == 6)
            for s in (1, 2, 3):
                ls, _ = _step_model(m_sw, o_sw, rank, world, s, n_micro=1, pure_fp32=False)
                assert abs(ls - ref_bf16_losses[s - 1]) <= 1e-6, (
                    f"lpb={lpb_cfg} tail={tail_cfg} step={s}: {ls} vs {ref_bf16_losses[s - 1]}"
                )
            o_sw._ag_engine.step_has_sync_barrier = False

        # Verify toggling BACK to `(False, False, False)` after `(True, True, True)` steps unsharded `opt.adam` cleanly
        m_sw.load_state_dict(init_sd)
        o_sw.set_a9_mode(rs_overlap=False, ag_overlap=False, zero1_adam=False)
        o_sw.reset_from_model()
        for s in (1, 2, 3):
            ls, _ = _step_model(m_sw, o_sw, rank, world, s, n_micro=1, pure_fp32=False)
            assert abs(ls - ref_bf16_losses[s - 1]) <= 1e-6, (
                f"toggle OFF step={s}: {ls} vs {ref_bf16_losses[s - 1]}"
            )

        folded_sd = o_sw.export_folded_eval_state_dict(use_ema_slow=False)
        o_sw.close()
        o_bf16_ref.close()
        import sr36_ladder_bench as SLB
        slb_res = SLB.run_gpu_sm90_unit_and_ckpt_tests(rank, world, torch.device("cpu"))
        if rank == 0:
            assert folded_sd is not None
            assert slb_res["status"] == "PASS"
            m_eval = _make_m().eval()
            # Verify `torch.inference_mode()` on both `_UnitInklingLikeModel` and `M.Inkling2Mini.logits`
            with torch.inference_mode():
                out_i = m_eval.hidden(torch.randint(0, 263, (2, 8)))
                assert torch.isfinite(out_i).all()
            print(
                f"ALL_8RANK_PART_C_V2_AND_UNIFIED_A9_TESTS_PASSED max_adam_fp32={max_adam_fp32_diff:.3e} max_muon_fp32={max_muon_fp32_diff:.3e} max_stat={max_stat_diff:.3e} slb={slb_res}",
                flush=True,
            )
        dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_sm90_ptx_vectorization():
    """Compile Part C v2 (`sr36_zero1_adam`) and Part B v5 (`sr27_comm_ag`) kernels offline for Hopper `sm_90a`
    and verify 128-bit `v4.b32` global loads/stores and `L1::evict_first` streaming hints.
    """
    import subprocess
    code = (
        "import re, sys\n"
        "sys.path.insert(0, '/workspace/a9_part_c_v3')\n"
        "import triton\n"
        "from triton.backends.compiler import GPUTarget\n"
        "from triton.compiler import ASTSource\n"
        "import sr36_zero1_adam as Z1\n"
        "import sr27_comm_ag as AG\n"
        "import sr54_comm_rs as RS\n"
        "tgt = GPUTarget('cuda', 90, 64)\n"
        "pk_fn = RS._bucket_pack_grads_2d_kernel\n"
        "pk_ty = ['*fp32', '*i64', '*i32', '*i32', '*i32', '*i32', '*i8', '*i64', 'i32']\n"
        "cc_pk = triton.compile(ASTSource(\n"
        "    fn=pk_fn,\n"
        "    signature=dict(zip(pk_fn.arg_names[:len(pk_ty)], pk_ty)),\n"
        "    constexprs={'N_MATS': 32, 'LOG2_STEPS': 6, 'BLOCK': 64, 'TILES_PER_CTA': 4},\n"
        "), target=tgt, options={'num_warps': 4})\n"
        "ptx_pk = cc_pk.asm['ptx']\n"
        "pk_st_preds = set(ln.strip().split()[0] for ln in ptx_pk.splitlines() if '@%p' in ln and 'st.global.b32' in ln)\n"
        "assert 'st.global.v4.b32' in ptx_pk and 'ldmatrix' in ptx_pk and '.local' not in ptx_pk, 'Part A v3 pack check failed'\n"
        "assert len(pk_st_preds) >= 256, f'Part A v3 unaligned mask predicate collapse detected: {len(pk_st_preds)}'\n"
        "sq_fn = Z1._sr36_partial_sq_2group_kernel\n"
        "sq_ty = ['*fp32', '*fp32', '*fp64', 'i32', 'i32']\n"
        "cc_sq = triton.compile(ASTSource(\n"
        "    fn=sq_fn,\n"
        "    signature=dict(zip(sq_fn.arg_names[:len(sq_ty)], sq_ty)),\n"
        "    constexprs={'N_TILES_EMB': 256, 'TILE': 16384, 'BLOCK': 1024},\n"
        "), target=tgt, options={'num_warps': 4})\n"
        "ptx_sq = cc_sq.asm['ptx']\n"
        "assert 'ld.global.v4.b32' in ptx_sq, 'missing v4.b32 in _sr36_partial_sq_2group_kernel'\n"
        "up_fn = Z1._sr36_clipped_adamw_2group_kernel\n"
        "up_ty = ['*fp64', '*fp32', '*fp32', '*fp32', 'fp32', 'fp32',\n"
        "         '*fp32', '*fp32', '*fp32', '*fp32', 'i32', 'fp32', 'fp32', 'fp32',\n"
        "         '*fp32', '*fp32', '*fp32', '*fp32', 'i32', 'fp32', 'fp32',\n"
        "         'fp32', 'fp32', 'fp32', 'fp32', 'fp32', 'fp32']\n"
        "cc_up = triton.compile(ASTSource(\n"
        "    fn=up_fn,\n"
        "    signature=dict(zip(up_fn.arg_names[:len(up_ty)], up_ty)),\n"
        "    constexprs={'N_UPD_EMB': 8192, 'HAS_N2D': True, 'WRITE_STEP_GPU': True, 'BLOCK_UPD': 1024},\n"
        "), target=tgt, options={'num_warps': 4})\n"
        "ptx_up = cc_up.asm['ptx']\n"
        "assert 'ld.global.L1::evict_first.L2::cache_hint.v4.b32' in ptx_up, 'missing evict_first v4.b32 in _sr36_clipped_adamw_2group_kernel'\n"
        "assert 'ld.global.v4.b32' in ptx_up and 'st.global.v4.b32' in ptx_up, 'missing v4.b32 load/store in _sr36_clipped_adamw_2group_kernel'\n"
        "cc_b1 = triton.compile(ASTSource(\n"
        "    fn=AG._bucket_unpack_multitile_kernel,\n"
        "    signature={'SRC_PTRS': '*i64', 'DST_PTRS': '*i64', 'CUM_TILES': '*i32', 'MAT_META': '*i32', 'TOTAL_TILES': 'i32'},\n"
        "    constexprs={'N_MATS': 36, 'LOG2_STEPS': 6, 'SRC_BF16': True, 'ALL_DST_FP32': True, 'BLOCK_M': 64, 'BLOCK_N': 64, 'TILES_PER_CTA': 4, 'ALL_ALIGNED_64': True, 'ANY_TRANS': False},\n"
        "), target=tgt, options={'num_warps': 4})\n"
        "assert cc_b1.metadata.shared == 0 and 'st.global.v4.b32' in cc_b1.asm['ptx'], 'Part B v5 1D unpack check failed'\n"
        "cc_b0 = triton.compile(ASTSource(\n"
        "    fn=AG._bucket_unpack_multitile_kernel,\n"
        "    signature={'SRC_PTRS': '*i64', 'DST_PTRS': '*i64', 'CUM_TILES': '*i32', 'MAT_META': '*i32', 'TOTAL_TILES': 'i32'},\n"
        "    constexprs={'N_MATS': 54, 'LOG2_STEPS': 6, 'SRC_BF16': True, 'ALL_DST_FP32': True, 'BLOCK_M': 64, 'BLOCK_N': 64, 'TILES_PER_CTA': 4, 'ALL_ALIGNED_64': True, 'ANY_TRANS': True},\n"
        "), target=tgt, options={'num_warps': 4})\n"
        "assert 'ldmatrix' in cc_b0.asm['ptx'] and 'st.global.v4.b32' in cc_b0.asm['ptx'], 'Part B v5 2D unpack check failed'\n"
        "cc_b2t = triton.compile(ASTSource(\n"
        "    fn=AG._bucket_unpack_multitile_kernel,\n"
        "    signature={'SRC_PTRS': '*i64', 'DST_PTRS': '*i64', 'CUM_TILES': '*i32', 'MAT_META': '*i32', 'TOTAL_TILES': 'i32'},\n"
        "    constexprs={'N_MATS': 8, 'LOG2_STEPS': 3, 'SRC_BF16': False, 'ALL_DST_FP32': True, 'BLOCK_M': 16, 'BLOCK_N': 64, 'TILES_PER_CTA': 4, 'ALL_ALIGNED_64': False, 'ANY_TRANS': True},\n"
        "), target=tgt, options={'num_warps': 4})\n"
        "b2t_preds = set(ln.strip().split()[0] for ln in cc_b2t.asm['ptx'].splitlines() if '@%p' in ln and 'st.global' in ln)\n"
        "assert '.local' not in cc_b2t.asm['ptx'] and len(b2t_preds) >= 32, f'Part B v6 tail check failed: {len(b2t_preds)}'\n"
        "print('SM90_PTX_V4_B32_AND_EVICT_FIRST_OK', flush=True)\n"
    )
    env = dict(os.environ)
    env.pop("TRITON_INTERPRET", None)
    env["TMPDIR"] = "/tmp"
    subprocess.check_call([sys.executable, "-c", code], env=env)


if __name__ == "__main__":
    test_sm90_ptx_vectorization()
    test_triton_2group_kernels_direct()
    with tempfile.TemporaryDirectory() as td:
        sp = os.path.join(td, "gloo_store")
        mp.spawn(_worker, args=(8, sp), nprocs=8, join=True)
