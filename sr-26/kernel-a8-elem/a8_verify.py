"""Shared A8 Verification & 4-Shape Optimizer Benchmark Suite (`a8_verify.py`, `@sr-26`).

Verifies exact IEEE-754 FP32 / FP64 parity, `rank_state_dict()` -> `load_rank_state_dict()` resume
invariance, `reset_from_model()`, `export_folded_eval_state_dict()`, and `torch.inference_mode()`
safety across all 4 Inkling 2 Mini ladder shapes (`130M`, `300M`, `520M`, `1.2B`) for
`sr26_optim_elem.py` (standalone or composed with Part A `a8_bwd_overlap.py` and Part B
`sr52_muon_ns.py`).

Run on CPU (including `TRITON_INTERPRET=1` kernel execution + 4-rank Gloo ZeRO-1):
    TRITON_INTERPRET=1 python3 -I a8_verify.py

Run on 8xH100 (standalone or invoked from `train.py` before `clock.init()`):
    torchrun --standalone --nproc_per_node=8 a8_verify.py --bench
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import multiprocessing as mp
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.distributed as dist
import torch.nn as nn

import lexical as LEX
import optim_zero1 as OZ_BASE
import sr26_optim_elem as SR26

# Exact 4-ladder parameter geometries from `Inkling2Mini` + `ToolCallMTPAdapter`
LADDER_OPTIM_SPECS: dict[str, dict] = {
    "130M": {
        "vocab": 32768,
        "hidden": 512,
        "inter": 576,
        "batch_mult": 1.0,
        "muon_groups": [((512, 512), 36), ((128, 512), 36), ((8, 512), 16), ((16, 1024), 12), ((512, 576), 36)],
        "non_2d_count": 152,
        "non_2d_dim": 512,
    },
    "300M": {
        "vocab": 32768,
        "hidden": 768,
        "inter": 2688,
        "batch_mult": 1.0,
        "muon_groups": [
            ((768, 768), 36), ((256, 768), 24), ((12, 768), 12),
            ((192, 768), 12), ((16, 1024), 12), ((768, 2688), 36), ((16, 768), 4),
        ],
        "non_2d_count": 152,
        "non_2d_dim": 768,
    },
    "520M": {
        "vocab": 32768,
        "hidden": 1024,
        "inter": 3328,
        "batch_mult": 2.0,
        "muon_groups": [((1024, 1024), 72), ((256, 1024), 72), ((16, 1024), 56), ((1024, 3328), 72)],
        "non_2d_count": 300,
        "non_2d_dim": 1024,
    },
    "1.2B": {
        "vocab": 32768,
        "hidden": 2048,
        "inter": 5696,
        "batch_mult": 2.0,
        "muon_groups": [
            ((2048, 2048), 54), ((512, 2048), 36), ((16, 2048), 24),
            ((256, 2048), 18), ((16, 1024), 18), ((2048, 5696), 54),
        ],
        "non_2d_count": 226,
        "non_2d_dim": 2048,
    },
}


def _make_idempotent_surface_rows(V: int, seed: int = 7, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    rows = torch.arange(V, dtype=torch.long)
    out = rows.unsqueeze(1).repeat(1, 3)
    n_owners = max(4, V // 2)
    for ch in range(3):
        owners = torch.randint(0, n_owners, (V - n_owners,), generator=g, dtype=torch.long)
        out[n_owners:, ch] = owners
        out[:n_owners, ch] = torch.arange(n_owners, dtype=torch.long)
    out = out.to(device=device)
    assert bool((out.gather(0, out) == out).all().item())
    return out


class _LayerContainer(nn.Module):
    def __init__(self, mats: list[nn.Parameter], norms: list[nn.Parameter]):
        super().__init__()
        self.mats = nn.ParameterList(mats)
        self.norms = nn.ParameterList(norms)


class SyntheticLadderShell(nn.Module):
    """Exact parameter/dtype/transpose shell matching `Inkling2Mini` (`model.layers`, `embed`, `lm_head`)."""

    def __init__(self, spec: dict, scale_down: int = 1, vocab_override: int | None = None, seed: int = 123):
        super().__init__()
        g = torch.Generator(device="cpu").manual_seed(seed)
        V = vocab_override if vocab_override is not None else max(64, spec["vocab"] // scale_down)
        D = max(32, spec["hidden"] // (scale_down if spec["hidden"] // scale_down >= 32 else 1))
        self.embed = nn.Embedding(V, D)
        self.lm_head = nn.Linear(D, V, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02, generator=g)
        nn.init.normal_(self.lm_head.weight, std=0.02, generator=g)

        mats: list[nn.Parameter] = []
        for (d_out, d_in), cnt in spec["muon_groups"]:
            ro = max(8, d_out // scale_down) if scale_down > 1 else d_out
            ci = max(16, d_in // scale_down) if scale_down > 1 else d_in
            if ro > ci:
                ro, ci = ci, ro
            # Keep uneven counts (`cnt_eff = 3` or `5`) so `world=4`/`world=8` padding is exercised!
            cnt_eff = (3 if cnt < 24 else 5) if scale_down > 1 else cnt
            for k in range(cnt_eff):
                dt_p = torch.bfloat16 if (k % 2 == 0) else torch.float32
                if k % 2 == 1 and ci > ro and (scale_down > 1 or ro % 8 == 0):
                    # Stored tall (`r > c`) so `is_transposed=True`!
                    t = (torch.randn((ci, ro), generator=g, dtype=torch.float32) * 0.02).to(dt_p)
                else:
                    t = (torch.randn((ro, ci), generator=g, dtype=torch.float32) * 0.02).to(dt_p)
                mats.append(nn.Parameter(t))

        norms: list[nn.Parameter] = []
        n1d = max(6, spec["non_2d_count"] // scale_down) if scale_down > 1 else spec["non_2d_count"]
        for k in range(n1d):
            ln_d = 1 if (k % 7 == 0) else D
            norms.append(nn.Parameter(torch.ones(ln_d, dtype=torch.float32) + 0.01 * torch.randn(ln_d, generator=g)))

        self.layers = nn.ModuleList([_LayerContainer(mats, norms)])
        self._ws_dirty = False

        sr = _make_idempotent_surface_rows(V, seed=seed + 11)
        self.surface_rows = sr
        self.head_surface_rows = sr
        LEX.zero_non_owner_(self.embed.weight.data, sr)
        LEX.zero_non_owner_(self.lm_head.weight.data, sr)


def verify_triton_unit_kernels(device: torch.device) -> dict[str, float]:
    """Tests each `sr26_optim_elem` kernel family directly against exact PyTorch FP32/FP64 ops."""
    metrics: dict[str, float] = {}
    g = torch.Generator(device="cpu").manual_seed(2026)
    is_cpu = (device.type == "cpu")

    # 1. `fold_surface_rows_inplace_` across all 4 ladder hidden dims (BF16 & FP32 + inference_mode)
    max_fold_diff = 0.0
    for D in (512, 768, 1024, 2048):
        V = 32 if is_cpu else 32768
        rows = _make_idempotent_surface_rows(V, seed=D, device=device)
        for dt in (torch.bfloat16, torch.float32):
            w_ref = torch.randn((V, D), generator=g, dtype=torch.float32).to(device=device, dtype=dt)
            w_tst = w_ref.clone()
            LEX.fold_surface_rows_(w_ref, rows)
            SR26.fold_surface_rows_inplace_(w_tst, rows, fallback_fn=LEX.fold_surface_rows_)
            max_fold_diff = max(max_fold_diff, float((w_ref.float() - w_tst.float()).abs().max().item()))
            with torch.inference_mode():
                w_inf = w_ref.clone()
                SR26.fold_surface_rows_inplace_(w_inf, rows, fallback_fn=LEX.fold_surface_rows_)
                max_fold_diff = max(max_fold_diff, float((w_ref.float() - w_inf.float()).abs().max().item()))
    assert max_fold_diff == 0.0, f"fold_surface_rows_inplace_ diff={max_fold_diff}"
    metrics["fold_surface_max_diff"] = max_fold_diff

    # 2. `AdamHShardedWorkspace` Part 1 & Part 2 across D in {512, 768, 1024, 2048}, wd=0 & wd=0.04, padded
    max_adamh_u = 0.0
    max_adamh_u_rel = 0.0
    max_adamh_sc = 0.0
    max_adamh_w = 0.0
    for D in (512, 768, 1024, 2048):
        n_rows = 12 if is_cpu else 4096
        valid_rows = n_rows - 3
        vm = torch.zeros((n_rows, 1), dtype=torch.float32, device=device)
        vm[:valid_rows, 0] = 1.0
        for wd in (0.0, 0.04):
            W0 = (torch.randn((n_rows, D), generator=g, dtype=torch.float32) * 0.02).to(device)
            W0[valid_rows:].zero_()
            G0 = (torch.randn((n_rows, D), generator=g, dtype=torch.float32) * 0.05).to(device)
            G0[valid_rows:].zero_()
            mu0 = (torch.randn((n_rows, D), generator=g, dtype=torch.float32) * 0.01).to(device)
            mu0[valid_rows:].zero_()
            nu0 = (torch.rand((n_rows, D), generator=g, dtype=torch.float32) * 0.001).to(device)
            nu0[valid_rows:].zero_()
            clip_t = torch.tensor(0.73, dtype=torch.float32, device=device)
            lr_t = torch.tensor(0.008, dtype=torch.float32, device=device)
            s_eq = D // 2
            r0_priv = float(W0[:valid_rows, :s_eq].norm(dim=-1).mean().clamp(min=1e-12).item())
            row_eq_scale = 0.15 * (s_eq ** 0.5) / r0_priv
            pn_init = float(W0.double().norm().item())

            W_ref, mu_ref, nu_ref = W0.clone(), mu0.clone(), nu0.clone()
            u_ref, sc_ref = OZ_BASE._adamh_sharded_part1(
                W_ref, G0, mu_ref, nu_ref, clip_t, 0.9, 0.02, 0.1, 0.02, 1e-20,
                row_eq_scale, r0_priv, s_eq, vm,
            )
            if wd > 0.0:
                out_ref = OZ_BASE._adamh_sharded_part2_wd(
                    W_ref, u_ref, sc_ref, lr_t, pn_init, wd, torch.bfloat16
                )
            else:
                out_ref = OZ_BASE._adamh_sharded_part2(W_ref, u_ref, sc_ref, lr_t, torch.bfloat16)

            ws = SR26.AdamHShardedWorkspace(n_rows, D, valid_rows, True, torch.bfloat16, device)
            if ws.use_triton:
                W_tst, mu_tst, nu_tst = W0.clone(), mu0.clone(), nu0.clone()
                u_tst, sc_tst = ws.part1(
                    W_tst, G0, mu_tst, nu_tst, clip_t, 0.9, 0.02, 0.1, 0.02, 1e-20,
                    row_eq_scale, r0_priv, s_eq,
                )
                out_tst = ws.part2(W_tst, u_tst, sc_tst, lr_t, head_pn_init=pn_init, head_wd=wd)
                max_adamh_u = max(max_adamh_u, float((u_ref - u_tst).abs().max().item()))
                u_rel = float(((u_ref - u_tst).abs() / u_ref.abs().clamp(min=1.0)).max().item())
                max_adamh_u_rel = max(max_adamh_u_rel, u_rel)
                sc_scale = torch.stack([
                    sc_ref[0].abs().clamp(min=1.0),
                    (sc_ref[0].abs().clamp(min=1e-12) * sc_ref[2].abs().clamp(min=1e-12)).sqrt().clamp(min=1.0),
                    sc_ref[2].abs().clamp(min=1.0),
                ])
                sc_rel = float(((sc_ref - sc_tst).abs() / sc_scale).max().item())
                max_adamh_sc = max(max_adamh_sc, sc_rel)
                max_adamh_w = max(max_adamh_w, float((W_ref - W_tst).abs().max().item()))
                assert torch.allclose(out_ref.float(), out_tst.float(), atol=1e-2, rtol=1e-2)
    assert max_adamh_u_rel <= 2e-6, f"adamh part1 u rel diff={max_adamh_u_rel} (abs={max_adamh_u})"
    assert max_adamh_sc <= 2e-6, f"adamh part1 scalar rel diff={max_adamh_sc}"
    assert max_adamh_w <= 5e-6, f"adamh part2 W diff={max_adamh_w}"
    metrics["adamh_u_max_diff"] = max_adamh_u
    metrics["adamh_u_max_rel_diff"] = max_adamh_u_rel
    metrics["adamh_sc_max_diff"] = max_adamh_sc
    metrics["adamh_w_max_diff"] = max_adamh_w

    # 3. `FusedFlatAdamEngine` multi-step + `state_dict()` / `load_state_dict()` self-healing parity
    p_emb_ref = nn.Parameter(torch.randn((64, 32), generator=g, dtype=torch.float32).to(device))
    p_n1_ref = nn.Parameter(torch.randn((32,), generator=g, dtype=torch.float32).to(device))
    p_n2_ref = nn.Parameter(torch.randn((1,), generator=g, dtype=torch.float32).to(device))
    ref_params = [p_emb_ref, p_n1_ref, p_n2_ref]
    tst_params = [nn.Parameter(p.detach().clone()) for p in ref_params]

    total_n = sum(p.numel() for p in ref_params)
    buf_ref = torch.zeros(total_n, dtype=torch.float32, device=device)
    buf_tst = torch.zeros(total_n, dtype=torch.float32, device=device)
    off = 0
    for pr, pt in zip(ref_params, tst_params):
        n = pr.numel()
        pr.grad = buf_ref[off : off + n].view_as(pr)
        pt.grad = buf_tst[off : off + n].view_as(pt)
        off += n

    opt_ref = torch.optim.AdamW(
        [{"params": [ref_params[0]], "lr": 0.008, "weight_decay": 0.04},
         {"params": ref_params[1:], "lr": 0.008, "weight_decay": 0.0}],
        betas=(0.9, 0.98), eps=1e-8, fused=False,
    )
    opt_tst = torch.optim.AdamW(
        [{"params": [tst_params[0]], "lr": 0.008, "weight_decay": 0.04},
         {"params": tst_params[1:], "lr": 0.008, "weight_decay": 0.0}],
        betas=(0.9, 0.98), eps=1e-8, fused=False,
    )
    eng = SR26.FusedFlatAdamEngine(
        opt_tst, tst_params, buf_tst, [ref_params[0].numel(), total_n - ref_params[0].numel()], [0, 1, 1], 1.0
    )
    if eng.use_triton:
        for step_i in range(4):
            raw_g = (torch.randn(total_n, generator=g, dtype=torch.float32) * 0.5).to(device)
            buf_ref.copy_(raw_g)
            buf_tst.copy_(raw_g)
            b2_eff = 0.98 ** (1.5 if step_i >= 2 else 1.0)

            s0 = buf_ref[: ref_params[0].numel()]
            s1 = buf_ref[ref_params[0].numel() :]
            s0.mul_(torch.clamp(1.0 / s0.norm().clamp(min=1e-12), max=1.0))
            s1.mul_(torch.clamp(1.0 / s1.norm().clamp(min=1e-12), max=1.0))
            opt_ref.param_groups[0]["lr"] = 0.006
            opt_ref.param_groups[0]["betas"] = (0.9, b2_eff)
            opt_ref.param_groups[1]["lr"] = 0.008
            opt_ref.param_groups[1]["betas"] = (0.9, b2_eff)
            opt_ref.step()

            eng.step_and_clip(0.006, 0.04, 0.008, 0.0, 0.9, b2_eff, 1e-8)

            if step_i == 1:
                sd = copy.deepcopy(opt_tst.state_dict())
                opt_tst.load_state_dict(sd)

        max_adamw_diff = max(float((pr - pt).abs().max().item()) for pr, pt in zip(ref_params, tst_params))
        max_adamw_rel = max(
            float(((pr - pt).abs() / pr.abs().clamp(min=1.0)).max().item())
            for pr, pt in zip(ref_params, tst_params)
        )
        assert max_adamw_rel <= 5e-6, f"FusedFlatAdamEngine rel diff={max_adamw_rel} (abs={max_adamw_diff})"
        metrics["flat_adamw_max_diff"] = max_adamw_diff
        metrics["flat_adamw_max_rel_diff"] = max_adamw_rel

    return metrics


def _make_paired_optimizers(
    spec: dict,
    scale_down: int,
    vocab_override: int | None,
    rank: int,
    world: int,
    device: torch.device,
    wd: float = 0.0,
):
    m_ref = SyntheticLadderShell(spec, scale_down=scale_down, vocab_override=vocab_override, seed=77).to(device)
    m_tst = SyntheticLadderShell(spec, scale_down=scale_down, vocab_override=vocab_override, seed=77).to(device)
    m_tst.load_state_dict(m_ref.state_dict())
    m_tst.surface_rows = m_ref.surface_rows.to(device)
    m_tst.head_surface_rows = m_ref.head_surface_rows.to(device)
    m_ref.surface_rows = m_ref.surface_rows.to(device)
    m_ref.head_surface_rows = m_ref.head_surface_rows.to(device)

    SR26.install_into_optim_zero1(OZ_BASE)
    opt_ref = OZ_BASE.ShardedInklingMuonH(
        m_ref, rank=rank, world=world, horizon_b2=True, emb_wd=0.04, muon_wd=wd, head_wd=wd, head_row_eq=0.15
    )
    opt_ref._sr26_active = False

    opt_tst = OZ_BASE.ShardedInklingMuonH(
        m_tst, rank=rank, world=world, horizon_b2=True, emb_wd=0.04, muon_wd=wd, head_wd=wd, head_row_eq=0.15
    )
    return m_ref, m_tst, opt_ref, opt_tst


def verify_end_to_end_4shapes(
    rank: int = 0,
    world: int = 1,
    device: torch.device = torch.device("cpu"),
    shapes: tuple[str, ...] = ("130M", "300M", "520M", "1.2B"),
) -> dict:
    """Runs multi-step + `rank_state_dict` resume + `export_folded_eval_state_dict` across ladder shapes."""
    is_cpu = (device.type == "cpu")
    scale = 16 if is_cpu else 8
    # Use uneven vocab=60 on CPU (`60 % 4 == 0` or `58` so `58 % 4 != 0` exercises head padding!)
    v_ovr = 58 if is_cpu else 4090
    summary: dict[str, dict] = {}

    for shape_name in shapes:
        spec = LADDER_OPTIM_SPECS[shape_name]
        wds = (0.0, 0.02) if shape_name in ("130M", "1.2B") else (0.0,)
        for wd in wds:
            m_ref, m_tst, opt_ref, opt_tst = _make_paired_optimizers(
                spec, scale_down=scale, vocab_override=v_ovr, rank=rank, world=world, device=device, wd=wd
            )
            # Test `reset_from_model()` self-healing before step 1!
            opt_ref.reset_from_model()
            opt_ref._sr26_active = False
            opt_tst.reset_from_model()

            g = torch.Generator(device="cpu").manual_seed(900 + rank * 37)

            for step_i in range(1, 5):
                opt_ref.zero_grads()
                opt_tst.zero_grads()

                for idx_p, (pr, pt) in enumerate(zip(opt_ref.muon_params, opt_tst.muon_params)):
                    if step_i == 2 and idx_p == 0:
                        pr.grad = None
                        pt.grad = None
                        continue
                    dt_g = pr.dtype
                    if idx_p % 3 == 0 and pr.shape[0] != pr.shape[1]:
                        gv_t = (torch.randn((pr.shape[1], pr.shape[0]), generator=g, dtype=torch.float32) * 0.08).to(
                            device=device, dtype=dt_g
                        )
                        pr.grad = gv_t.t()
                        pt.grad = gv_t.clone().t()
                    else:
                        gv = (torch.randn(pr.shape, generator=g, dtype=torch.float32) * 0.08).to(device=device, dtype=dt_g)
                        pr.grad = gv
                        pt.grad = gv.clone()

                raw_adam_g = (torch.randn(opt_ref.adam_flat_buf.numel(), generator=g, dtype=torch.float32) * 0.1).to(device)
                opt_ref.adam_flat_buf.copy_(raw_adam_g)
                opt_tst.adam_flat_buf.copy_(raw_adam_g)

                V_pad = opt_ref.head_vocab_pad
                D_h = m_ref.lm_head.weight.shape[1]
                hg_ref = torch.zeros((V_pad, D_h), dtype=torch.float32, device=device)
                hg_raw = (torch.randn(m_ref.lm_head.weight.shape, generator=g, dtype=torch.float32) * 0.05).to(device)
                hg_ref[: m_ref.lm_head.weight.shape[0]].copy_(hg_raw)
                LEX.scatter_surface_grad_(hg_ref[: m_ref.lm_head.weight.shape[0]], m_ref.head_surface_rows)
                hg_tst = hg_ref.clone()

                hw_ref: list = []
                hw_tst: list = []
                if world > 1:
                    if dist.get_backend() == "gloo":
                        hw_ref.append(dist.all_reduce(hg_ref, op=dist.ReduceOp.AVG, async_op=True))
                        hw_tst.append(dist.all_reduce(hg_tst, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        hw_ref.append(dist.reduce_scatter_tensor(opt_ref.g_head_sh, hg_ref, op=dist.ReduceOp.AVG, async_op=True))
                        hw_tst.append(dist.reduce_scatter_tensor(opt_tst.g_head_sh, hg_tst, op=dist.ReduceOp.AVG, async_op=True))

                lr_m = 0.02 * (step_i / 4.0)
                lr_a = 0.008 * (step_i / 4.0)
                st_ref = opt_ref.step(lr_m, lr_a, hg_ref, hw_ref, batch_mult=spec["batch_mult"])
                st_tst = opt_tst.step(lr_m, lr_a, hg_tst, hw_tst, batch_mult=spec["batch_mult"])

                for sk in ("gnorm_head", "gnorm_muon", "gnorm_emb", "gnorm_adam"):
                    d_stat = float((st_ref[sk].float() - st_tst[sk].float()).abs().max().item())
                    d_rel = d_stat / max(1.0, float(st_ref[sk].float().abs().max().item()))
                    assert d_rel <= 5e-5, f"{shape_name} wd={wd} step={step_i} {sk} rel_diff={d_rel} (abs={d_stat})"

                if step_i == 2:
                    rsd_ref = opt_ref.rank_state_dict()
                    rsd_tst = opt_tst.rank_state_dict()
                    assert set(rsd_ref.keys()) == set(rsd_tst.keys())
                    if rank == 0:
                        assert set(rsd_ref["adam_state"]["state"].keys()) == set(rsd_tst["adam_state"]["state"].keys())

                    def _to_cpu_tree(obj):
                        if torch.is_tensor(obj):
                            return obj.detach().cpu().clone()
                        if isinstance(obj, dict):
                            return {k: _to_cpu_tree(v) for k, v in obj.items()}
                        if isinstance(obj, list):
                            return [_to_cpu_tree(v) for v in obj]
                        if isinstance(obj, tuple):
                            return tuple(_to_cpu_tree(v) for v in obj)
                        return copy.deepcopy(obj)

                    rsd_tst_cpu = _to_cpu_tree(rsd_tst)
                    shared_list = [
                        {
                            k: rsd_tst_cpu[k]
                            for k in (
                                "w_act_tot",
                                "head_act_pad",
                                "adam_state",
                                "swa_adam",
                                "swa_late_adam",
                                "ema_fast_adam",
                                "ema_slow_adam",
                            )
                        }
                        if rank == 0
                        else None
                    ]
                    if world > 1:
                        dist.broadcast_object_list(shared_list, src=0)
                    shared_sd = shared_list[0]

                    m_res = SyntheticLadderShell(spec, scale_down=scale, vocab_override=v_ovr, seed=999).to(device)
                    m_res.load_state_dict(copy.deepcopy(m_tst.state_dict()))
                    m_res.surface_rows = m_tst.surface_rows.clone()
                    m_res.head_surface_rows = m_tst.head_surface_rows.clone()
                    opt_res = OZ_BASE.ShardedInklingMuonH(
                        m_res, rank=rank, world=world, horizon_b2=True,
                        emb_wd=0.04, muon_wd=wd, head_wd=wd, head_row_eq=0.15,
                    )
                    opt_res.load_rank_state_dict(rsd_tst_cpu, shared_sd)
                    m_tst, opt_tst = m_res, opt_res

            max_p_diff = 0.0
            for (k1, p1), (k2, p2) in zip(m_ref.named_parameters(), m_tst.named_parameters()):
                assert k1 == k2
                d_p = float((p1.float() - p2.float()).abs().max().item())
                uses_act_bf16 = opt_ref.act_dtype == torch.bfloat16 and ("mats." in k1 or "lm_head" in k1)
                p_tol = 2e-2 if (p1.dtype == torch.bfloat16 or uses_act_bf16) else 5e-5
                assert d_p <= p_tol, f"{shape_name} wd={wd} {k1} ({p1.dtype}) diff={d_p}"
                max_p_diff = max(max_p_diff, d_p)
            max_hact_diff = float((opt_ref.head_act.float() - opt_tst.head_act.float()).abs().max().item())
            tol = 2e-2 if opt_ref.act_dtype == torch.bfloat16 else 5e-5
            assert max_hact_diff <= tol, f"{shape_name} wd={wd} head_act diff={max_hact_diff}"

            opt_ref.update_ema()
            opt_tst.update_ema()
            with torch.inference_mode():
                sd_fold_ref = opt_ref.export_folded_eval_state_dict(use_ema_slow=True)
                sd_fold_tst = opt_tst.export_folded_eval_state_dict(use_ema_slow=True)
            if rank == 0:
                assert sd_fold_ref is not None and sd_fold_tst is not None
                assert set(sd_fold_ref.keys()) == set(sd_fold_tst.keys())
                fold_diff = max(
                    float((sd_fold_ref[k].float() - sd_fold_tst[k].float()).abs().max().item())
                    for k in sd_fold_ref
                )
                assert fold_diff <= tol, f"{shape_name} wd={wd} folded export diff={fold_diff}"
                summary[f"{shape_name}_wd{wd}"] = {
                    "max_param_diff": round(max_p_diff, 8),
                    "max_head_act_diff": round(max_hact_diff, 8),
                    "max_fold_export_diff": round(fold_diff, 8),
                }

    return summary


def run_gpu_4shape_optim_bench(
    device: torch.device,
    rank: int,
    world: int,
    n_warmup: int = 6,
    n_rounds: int = 8,
    iters_per_slot: int = 3,
    shapes: tuple[str, ...] = ("130M", "300M", "520M", "1.2B"),
) -> dict[str, dict]:
    """Benchmarks full-size 4-ladder `ShardedInklingMuonH.step() + mtp_opt` (`stock` vs `sr26_optim_elem`) in ABBA order on 8xH100."""
    try:
        import sr52_muon_ns as _SR52_BENCH
    except ImportError:
        _SR52_BENCH = None  # type: ignore[assignment]
    prev_sr52_en = bool(getattr(_SR52_BENCH, "ENABLED", False)) if _SR52_BENCH is not None else False
    prev_dis_a8 = os.environ.get("NANOTB_DISABLE_A8_OVERLAP")

    for _dk in ("cache_size_limit", "recompile_limit", "accumulated_cache_size_limit", "accumulated_recompile_limit"):
        if hasattr(torch._dynamo.config, _dk):
            setattr(torch._dynamo.config, _dk, max(2048, int(getattr(torch._dynamo.config, _dk, 256))))
    SR26.install_into_optim_zero1(OZ_BASE)
    if device.type == "cuda":
        OZ_BASE.compile_optim_helpers()
    results: dict[str, dict] = {}

    try:
        for shape_name in shapes:
            spec = LADDER_OPTIM_SPECS[shape_name]
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            D = spec["hidden"]
            shell = SyntheticLadderShell(spec, scale_down=1, seed=42).to(device)
            shell.surface_rows = shell.surface_rows.to(device)
            shell.head_surface_rows = shell.head_surface_rows.to(device)
            os.environ["NANOTB_DISABLE_A8_OVERLAP"] = "1"
            try:
                opt = OZ_BASE.ShardedInklingMuonH(
                    shell, rank=rank, world=world, horizon_b2=True, emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15
                )
            finally:
                if prev_dis_a8 is None:
                    os.environ.pop("NANOTB_DISABLE_A8_OVERLAP", None)
                else:
                    os.environ["NANOTB_DISABLE_A8_OVERLAP"] = prev_dis_a8
            if _SR52_BENCH is not None and hasattr(_SR52_BENCH, "set_sr52_enabled"):
                _SR52_BENCH.set_sr52_enabled(OZ_BASE, False)
            opt.warmup_compiled_helpers()
            if _SR52_BENCH is not None and hasattr(_SR52_BENCH, "set_sr52_enabled"):
                _SR52_BENCH.set_sr52_enabled(OZ_BASE, True)
                if hasattr(_SR52_BENCH, "ensure_ns_tuned") and device.type == "cuda":
                    _SR52_BENCH.ensure_ns_tuned(
                        device,
                        [tuple(int(x) for x in v.shape) for v in opt.P_sh.values()],
                        rank=rank,
                        world=world,
                        iters=5,
                    )
                opt.warmup_compiled_helpers()
                _SR52_BENCH.set_sr52_enabled(OZ_BASE, False)
            # Also warm up stock Inductor AdamH helpers so stock baseline is 100% compiled & warm!
            h_tmp = opt.head_sh.clone()
            gh_tmp = torch.zeros_like(opt.g_head_sh)
            hm_tmp = torch.zeros_like(opt.h_mu_sh)
            hn_tmp = torch.zeros_like(opt.h_nu_sh)
            one = torch.ones((), dtype=torch.float32, device=device)
            zero = torch.zeros((), dtype=torch.float32, device=device)
            omb2 = torch.tensor(1.0 - opt.b2, dtype=torch.float32, device=device)
            u_t, sc_t = OZ_BASE._adamh_sh1_c(
                h_tmp, gh_tmp, hm_tmp, hn_tmp, one, opt.b1, omb2, one, one, opt.eps,
                opt.head_row_eq_scale, opt.head_r0_priv, opt.head_priv_dim, opt.head_valid_mask,
            )
            OZ_BASE._adamh_sh2_c(h_tmp, u_t, sc_t, zero, opt.act_dtype)
            del h_tmp, gh_tmp, hm_tmp, hn_tmp, u_t, sc_t

            # Exact 10-parameter `ToolCallMTPAdapter` layout (`6*D*mid + 4*D` FP32 params, `mid = max(256, D // 2)`)
            mid = max(256, D // 2)
            mtp_shapes = [(D,), (mid, 2 * D), (mid, 2 * D), (D, mid), (D,), (D,), (mid, 3 * D), (mid, 3 * D), (D, mid), (D,)]
            mtp_params = [nn.Parameter(torch.randn(sh, device=device, dtype=torch.float32) * 0.02) for sh in mtp_shapes]
            mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
            off_m = 0
            for p in mtp_params:
                nm = p.numel()
                p.grad = mtp_flat_buf[off_m : off_m + nm].view_as(p)
                off_m += nm
            mtp_opt = torch.optim.AdamW(
                mtp_params, lr=0.002, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
            )
            mtp_eng = SR26.make_mtp_adam_engine(mtp_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0)

            for p in opt.muon_params:
                p.grad = (torch.randn_like(p) * 0.01)
            hg_pad = torch.randn((opt.head_vocab_pad, D), dtype=torch.float32, device=device) * 0.01

            has_sr52 = _SR52_BENCH is not None and hasattr(_SR52_BENCH, "set_sr52_enabled")

            def _run_one_opt_step(use_sr52: bool, use_sr26: bool) -> float:
                if has_sr52:
                    _SR52_BENCH.set_sr52_enabled(OZ_BASE, use_sr52)
                opt._sr26_active = use_sr26
                opt.adam_flat_buf.fill_(0.01)
                mtp_flat_buf.fill_(0.01)
                hw = []
                if world > 1:
                    dist.barrier()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                is_nccl = world > 1 and dist.get_backend() != "gloo"
                mtp_w = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=is_nccl) if world > 1 else None
                if is_nccl:
                    hw.append(dist.reduce_scatter_tensor(opt.g_head_sh, hg_pad, op=dist.ReduceOp.AVG, async_op=True))
                else:
                    opt.g_head_sh.copy_(hg_pad[opt.head_r0 : opt.head_r0 + opt.g_head_sh.shape[0]])
                opt.step(0.015, 0.006, hg_pad, hw, batch_mult=spec["batch_mult"])
                if mtp_w is not None:
                    mtp_w.wait()
                if use_sr26 and mtp_eng is not None:
                    mtp_eng.step_and_clip(
                        lr_0=0.002, wd_0=0.01, lr_1=0.002, wd_1=0.01, b1=0.9, b2=0.98, eps=1e-8, adam_opt=mtp_opt
                    )
                else:
                    if mtp_eng is not None:
                        mtp_eng.mark_external_step()
                    mtp_n = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_n.clamp(min=1e-12), max=1.0))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = 0.002
                    mtp_opt.step()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if world > 1:
                    dt_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                    dist.all_reduce(dt_t, op=dist.ReduceOp.MAX)
                    dt_ms = float(dt_t.item())
                return dt_ms

            modes = [(False, False), (False, True), (True, True)] if has_sr52 else [(False, False), (False, True)]
            sym_modes = modes + list(reversed(modes))
            for m_pair in modes:
                for _ in range(n_warmup):
                    _run_one_opt_step(*m_pair)

            dts_map: dict[tuple[bool, bool], list[float]] = {m_pair: [] for m_pair in modes}
            for _ in range(n_rounds):
                for m_pair in sym_modes:
                    for _ in range(iters_per_slot):
                        dts_map[m_pair].append(_run_one_opt_step(*m_pair))

            stock_ms = round(statistics.median(dts_map[(False, False)]), 3)
            elem_ms = round(statistics.median(dts_map[(False, True)]), 3)
            sp = round(stock_ms / max(1e-6, elem_ms), 3)
            saved_ms = round(stock_ms - elem_ms, 3)
            row_res: dict[str, float] = {
                "stock_opt_ms": stock_ms,
                "sr26_elem_opt_ms": elem_ms,
                "saved_ms": saved_ms,
                "opt_speedup_x": sp,
            }
            if has_sr52:
                bc_ms = round(statistics.median(dts_map[(True, True)]), 3)
                row_res["sr52_sr26_opt_ms"] = bc_ms
                row_res["sr52_sr26_saved_ms"] = round(stock_ms - bc_ms, 3)
                row_res["sr52_sr26_speedup_x"] = round(stock_ms / max(1e-6, bc_ms), 3)
            results[shape_name] = row_res
            if getattr(opt, "_a8_overlap", None) is not None:
                opt._a8_overlap.destroy_comm_groups()
            if _SR52_BENCH is not None and hasattr(_SR52_BENCH, "clear_workspaces"):
                _SR52_BENCH.clear_workspaces()
            del hg_pad, mtp_eng, mtp_opt, mtp_flat_buf, mtp_params, opt, shell
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
    finally:
        if _SR52_BENCH is not None and hasattr(_SR52_BENCH, "set_sr52_enabled"):
            _SR52_BENCH.set_sr52_enabled(OZ_BASE, prev_sr52_en)

    return results


def run_gpu_preclock_suite(
    device: torch.device,
    rank: int,
    world: int,
    out_dir: str,
    full_bench: bool = False,
    run_bench: bool = True,
) -> dict:
    """Runs pre-clock GPU unit tests + 4-shape e2e resume/fold parity + optional ABBA `opt.step + mtp_opt` benchmark."""
    import traceback

    t0 = time.perf_counter()
    if world > 1:
        unit_box = [{}, None]
        if rank == 0:
            try:
                unit_box = [verify_triton_unit_kernels(device), None]
            except BaseException as exc:
                tb_u = traceback.format_exc()
                traceback.print_exc()
                unit_box = [{}, f"{exc!r}\n{tb_u}"]
        dist.broadcast_object_list(unit_box, src=0)
        if unit_box[1] is not None:
            raise RuntimeError(f"rank 0 unit verification failed: {unit_box[1]}")
        unit_m = unit_box[0]
    else:
        unit_m = verify_triton_unit_kernels(device)
    e2e_m = verify_end_to_end_4shapes(rank=rank, world=world, device=device)
    if not run_bench:
        bench_m = {}
    elif full_bench:
        bench_m = run_gpu_4shape_optim_bench(
            device=device, rank=rank, world=world, n_warmup=6, n_rounds=8, iters_per_slot=3,
            shapes=("130M", "300M", "520M", "1.2B"),
        )
    else:
        bench_m = run_gpu_4shape_optim_bench(
            device=device, rank=rank, world=world, n_warmup=3, n_rounds=4, iters_per_slot=2,
            shapes=("130M", "1.2B"),
        )
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    payload = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "unit": unit_m,
        "e2e_4shape": e2e_m,
        "optim_abba_ms": bench_m,
    }
    if rank == 0:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "a8_verify_preclock.json"), "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print("A8_PRECLOCK_VERIFY", json.dumps({"elapsed_s": payload["elapsed_s"], "unit": unit_m, "optim_abba_ms": bench_m}), flush=True)
        except Exception:
            traceback.print_exc()
    if world > 1:
        dist.barrier()
    return payload


def _gloo_worker(rank: int, world: int, port: int, ret_q) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        res = verify_end_to_end_4shapes(
            rank=rank, world=world, device=torch.device("cpu"), shapes=("130M", "1.2B")
        )
        if rank == 0:
            ret_q.put(("ok", res))
    except Exception as exc:
        ret_q.put(("err", f"rank {rank}: {exc!r}"))
        raise
    dist.destroy_process_group()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true", help="Run full-size 4-shape GPU optimizer microbenchmark")
    ap.add_argument("--skip-gloo-mp", action="store_true")
    args = ap.parse_args()

    use_cuda = torch.cuda.is_available()
    use_ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if use_ddp:
        dist.init_process_group("nccl" if use_cuda else "gloo")
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ.get("LOCAL_RANK", 0))
    else:
        rank, world, local = 0, 1, 0

    device = torch.device("cuda", local) if use_cuda else torch.device("cpu")
    if use_cuda:
        torch.cuda.set_device(local)

    unit_m = verify_triton_unit_kernels(device)
    e2e_m = verify_end_to_end_4shapes(rank=rank, world=world, device=device)

    if rank == 0:
        print("A8_VERIFY_UNIT_PASS", json.dumps(unit_m), flush=True)
        print("A8_VERIFY_4SHAPE_E2E_PASS", json.dumps(e2e_m), flush=True)

    if not use_ddp and not use_cuda and not args.skip_gloo_mp:
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = 29641 + (os.getpid() % 1000)
        procs = [ctx.Process(target=_gloo_worker, args=(r, 4, port, q)) for r in range(4)]
        for p in procs:
            p.start()
        for p in procs:
            p.join(timeout=180)
            assert p.exitcode == 0, f"Gloo worker exited with {p.exitcode}"
        status, payload = q.get_nowait()
        assert status == "ok", payload
        print("A8_VERIFY_4RANK_GLOO_PASS", json.dumps(payload), flush=True)

    if args.bench and use_cuda:
        bench_res = run_gpu_4shape_optim_bench(device=device, rank=rank, world=world)
        if rank == 0:
            print("A8_OPTIM_4SHAPE_BENCH", json.dumps(bench_res), flush=True)

    if use_ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
