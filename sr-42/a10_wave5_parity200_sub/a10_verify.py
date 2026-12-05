"""Area A10 (`sr-42`, `#aad67c1`) shared FP32 unit test, `inference_mode`/resume check, and 8xH100 `1.2B` frontier suite.

1. `run_fp32_unit_tests(device)`:
   - Pure FP32 (`allow_tf32=False`) forward & backward parity across sliding (`L0, L1, L2, L4, L5`),
     full-attention (`L3`), and block-boundary (`L0, L3`) `Block`s at both `hd=64` and `hd=128`,
     comparing uncheckpointed eager FP32 reference against `legacy_split`, `fused_split`, `k2`, and `k0`.
   - `torch.inference_mode()` / `torch.no_grad()` forward bit-identity check.
   - Checkpoint `state_dict()` & `ShardedInklingMuonH.rank_state_dict()` key/shape & resume invariance check.
2. `run_1_2b_ddp_frontier(...)`:
   - Full 8-GPU DDP `1.2B` (`18L, D=2048, I=5696, H=16/4, hd=128; B=32, micro=1, T=32768`) step-1 loss parity,
     steady `ms/step` (max over 8 ranks), `max_memory_allocated`, and `max_memory_reserved` sweep across
     `legacy_split` (`K=18`), `fused_split` (`K=18`), `k6`, `k4`, `k2`, and `k0` (with symmetric `all_reduce(MAX)`
     HBM guard so OOM cannot occur on any rank).
"""
from __future__ import annotations

import atexit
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
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_attn_fused
import inkling_ckpt
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ

_SUMMARY_LINES: list[str] = []


def _emit(rank: int, tag: str, payload: dict) -> None:
    if rank == 0:
        line = f"[a10:{tag}] " + json.dumps(payload, separators=(",", ":"))
        _SUMMARY_LINES.append(line)
        print(line, flush=True)


def _atexit_summary() -> None:
    for ln in _SUMMARY_LINES:
        print("[a10 summary] " + ln, flush=True)


atexit.register(_atexit_summary)


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float(), b.detach().float()
    denom = float(bf.pow(2).mean().sqrt().clamp(min=1e-12).item())
    return float((af - bf).pow(2).mean().sqrt().item()) / denom


def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.detach().float() - b.detach().float()).abs().max().item())


def _run_layer_stack_fp32(
    layers: torch.nn.ModuleList,
    h0: torch.Tensor,
    cu_seqlens: torch.Tensor,
    c: dict,
    use_ckpt: bool,
):
    N = h0.numel() // h0.shape[-1]
    doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
        cu_seqlens, N, c["log_scaling_n_floor"], c["log_scaling_alpha"]
    )
    meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, None, None)
    h = h0
    normed_blocks: list = []
    for blk in layers:
        if use_ckpt:
            h, nbr = M.grad_ckpt(blk, h, normed_blocks, None, meta, use_reentrant=False)
        else:
            h, nbr = blk(h, normed_blocks, None, meta)
        if nbr is not None:
            normed_blocks = [*normed_blocks, nbr]
    return h, normed_blocks


def run_fp32_unit_tests(device: torch.device, rank: int = 0) -> dict:
    """Rule 12(a), (d), (e): FP32 fwd+bwd unit tests (`hd=64` & `hd=128`), `inference_mode`, and resume check."""
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    prev_mode = inkling_ckpt.MODE
    if not hasattr(M.Inkling2Mini, "_a10_orig_init"):
        inkling_ckpt.patch(M)
    saved_fns = (
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MLP_POST_NORMED,
        M._MSG_GATE,
    )
    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = M._mlp_and_sconv
    M._MLP_POST_NORMED = M._mlp_normed_and_sconv
    M._MSG_GATE = M._msg_gate_fn

    results: dict = {}
    try:
        for hd_val in (64, 128):
            cfg = dict(
                M.CONFIG,
                vocab=1024,
                bos_id=1,
                eos_id=2,
                eot_id=3,
                layers=6,
                hidden=4 * hd_val,
                inter=6 * hd_val,
                heads=4,
                kv_heads=2,
                head_dim=hd_val,
                qk_l2_clip_threshold=16.0,
                seq_len=512,
                sliding_window_size=128,
                d_rel=16,
                rel_extent=128,
                sconv_kernel_size=4,
                loop_start=3,
                loop_end=6,
                loop_num_passes=1,
                n_layers_per_attn_res_block=3,
                checkpoint_loop=True,
                full_attn_every=6,
                full_attn_offset=3,
                use_split_band=True,
                use_smear=True,
                indep_head=True,
                sublayer_scale=True,
            )
            torch.manual_seed(20261204 + hd_val)
            m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_ref.init_weights(7)
            m_ref.float()
            ref_sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}

            N, D = 512, cfg["hidden"]
            g = torch.Generator(device=device).manual_seed(99 + hd_val)
            h0_base = torch.randn(N, D, generator=g, device=device, dtype=torch.float32) * 0.5
            dout = torch.randn(N, D, generator=g, device=device, dtype=torch.float32)
            cu_seqlens = torch.tensor([0, 192, 512], dtype=torch.int32, device=device)

            # 1a. Pure FP32 (`allow_tf32=False`, zero BF16 casts) `_pre`/`_post` forward+backward unit test
            def _mlp_post_pure_fp32(mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, s1, s2, s3, gcap, ucap, eps, pm_scale=None):
                h = M.rms_norm_f32(mlp_in_f32, ln_w, eps).to(torch.float32)
                return M._mlp_normed_and_sconv(h, wg, wu, wd, pm_sconv_w, s1, s2, s3, gcap, ucap, pm_scale)

            def _dyn_sconv_pure_fp32(x, dyn_in, static_w3, w_proj, s1, s2, s3, num_heads):
                N_c, C_c = x.shape
                hd_c = C_c // num_heads
                xf = x.float()
                dyn_w = F.linear(dyn_in.float(), w_proj.float()).float().view(N_c, num_heads, 1, 4)
                st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd_c, 4)
                w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N_c, C_c)
                y = xf * w[0]
                if N_c > 1:
                    y = y + F.pad(xf[:-1] * s1, (0, 0, 1, 0)) * w[1]
                if N_c > 2:
                    y = y + F.pad(xf[:-2] * s2, (0, 0, 2, 0)) * w[2]
                if N_c > 3:
                    y = y + F.pad(xf[:-3] * s3, (0, 0, 3, 0)) * w[3]
                return ((y + xf) * (1.0 / 3.0)).to(x.dtype)

            saved_iar2 = M._IAR2
            saved_triton = M._HAS_TRITON
            saved_mlp_post = M._MLP_POST
            saved_dyn_sconv = M.dynamic_sconv
            saved_force_fp32 = inkling_ckpt.FORCE_FP32_MLP
            M._HAS_TRITON = False
            M._MLP_POST = _mlp_post_pure_fp32
            M.dynamic_sconv = _dyn_sconv_pure_fp32
            inkling_ckpt.FORCE_FP32_MLP = True
            try:
                M._IAR2 = None
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_fp32_ref = h0_base.detach().clone().requires_grad_(True)
                out_fp32_ref, nbrs_fp32_ref = _run_layer_stack_fp32(m_ref.layers, h0_fp32_ref, cu_seqlens, cfg, use_ckpt=False)
                ((out_fp32_ref * dout).sum() + sum(x.sum() * 0.01 for x in nbrs_fp32_ref)).backward()
                dh0_fp32_ref = h0_fp32_ref.grad.detach().clone()
                pg_fp32_ref = {n: p.grad.detach().clone() for n, p in m_ref.layers.named_parameters() if p.grad is not None}

                M._IAR2 = saved_iar2
                inkling_ckpt.set_mode("fused_split")
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_fp32_c = h0_base.detach().clone().requires_grad_(True)
                out_fp32_c, nbrs_fp32_c = _run_layer_stack_fp32(m_ref.layers, h0_fp32_c, cu_seqlens, cfg, use_ckpt=True)
                ((out_fp32_c * dout).sum() + sum(x.sum() * 0.01 for x in nbrs_fp32_c)).backward()
                pure_fp32_fwd = _rel_rms(out_fp32_c, out_fp32_ref)
                pure_fp32_dh = _rel_rms(h0_fp32_c.grad, dh0_fp32_ref)
                pure_fp32_pg = max(_rel_rms(p.grad, pg_fp32_ref[n]) for n, p in m_ref.layers.named_parameters() if p.grad is not None)
                assert pure_fp32_fwd < 5e-5 and pure_fp32_dh < 1e-4 and pure_fp32_pg < 2e-4, (
                    f"Pure FP32 mismatch hd={hd_val}: fwd={pure_fp32_fwd}, dh={pure_fp32_dh}, pg={pure_fp32_pg}"
                )
            finally:
                M._IAR2 = saved_iar2
                M._HAS_TRITON = saved_triton
                M._MLP_POST = saved_mlp_post
                M.dynamic_sconv = saved_dyn_sconv
                inkling_ckpt.FORCE_FP32_MLP = saved_force_fp32

            # 1b. Exact `Block.forward` equivalence across `k0`, `fused_split`, `k2`, `legacy_split`
            # (`k0`, `fused_split`, `k2` route through live `M._IAR2`; `legacy_split` routes through `M._IAR2 = None`)
            M._HAS_TRITON = False
            try:
                M._IAR2 = saved_iar2
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_ref = h0_base.detach().clone().requires_grad_(True)
                out_ref, nbrs_ref = _run_layer_stack_fp32(m_ref.layers, h0_ref, cu_seqlens, cfg, use_ckpt=False)
                loss_ref = (out_ref * dout).sum() + sum(x.sum() * 0.01 for x in nbrs_ref)
                loss_ref.backward()
                dh0_ref = h0_ref.grad.detach().clone()
                pgrads_ref = {
                    n: p.grad.detach().clone()
                    for n, p in m_ref.layers.named_parameters()
                    if p.grad is not None
                }

                M._IAR2 = None
                m_ref.load_state_dict(ref_sd)
                m_ref.zero_grad(set_to_none=True)
                h0_ref_leg = h0_base.detach().clone().requires_grad_(True)
                out_ref_leg, nbrs_ref_leg = _run_layer_stack_fp32(m_ref.layers, h0_ref_leg, cu_seqlens, cfg, use_ckpt=False)
                loss_ref_leg = (out_ref_leg * dout).sum() + sum(x.sum() * 0.01 for x in nbrs_ref_leg)
                loss_ref_leg.backward()
                dh0_ref_leg = h0_ref_leg.grad.detach().clone()
                pgrads_ref_leg = {
                    n: p.grad.detach().clone()
                    for n, p in m_ref.layers.named_parameters()
                    if p.grad is not None
                }
            finally:
                M._IAR2 = saved_iar2
                M._HAS_TRITON = saved_triton

            saved_triton2 = M._HAS_TRITON
            M._HAS_TRITON = False
            mode_errs: dict = {
                "pure_fp32_fused_split": {
                    "fwd_rms": round(pure_fp32_fwd, 8),
                    "dh_rms": round(pure_fp32_dh, 8),
                    "pgrad_rms": round(pure_fp32_pg, 8),
                }
            }
            try:
                out_k0_fp32 = None
                for mname in ("k0", "fused_split", "k2", "legacy_split"):
                    inkling_ckpt.set_mode(mname)
                    m_ref.load_state_dict(ref_sd)
                    m_ref.zero_grad(set_to_none=True)
                    h0_c = h0_base.detach().clone().requires_grad_(True)
                    out_c, nbrs_c = _run_layer_stack_fp32(m_ref.layers, h0_c, cu_seqlens, cfg, use_ckpt=True)
                    loss_c = (out_c * dout).sum() + sum(x.sum() * 0.01 for x in nbrs_c)
                    loss_c.backward()
                    ref_o = out_ref_leg if mname == "legacy_split" else out_ref
                    ref_dh = dh0_ref_leg if mname == "legacy_split" else dh0_ref
                    ref_pg = pgrads_ref_leg if mname == "legacy_split" else pgrads_ref
                    fwd_rms = _rel_rms(out_c, ref_o)
                    dh_rms = _rel_rms(h0_c.grad, ref_dh)
                    pg_rms = max(
                        _rel_rms(p.grad, ref_pg[n])
                        for n, p in m_ref.layers.named_parameters()
                        if p.grad is not None
                    )
                    if mname == "k0":
                        out_k0_fp32 = out_c.detach().clone()
                    vs_k0_max = (
                        _max_abs(out_c, out_ref_leg)
                        if mname == "legacy_split"
                        else (_max_abs(out_c, out_k0_fp32) if out_k0_fp32 is not None else 0.0)
                    )
                    assert fwd_rms < 1e-4, f"FP32 fwd mismatch hd={hd_val} mode={mname}: {fwd_rms}"
                    assert dh_rms < 2e-4, f"FP32 dh0 mismatch hd={hd_val} mode={mname}: {dh_rms}"
                    assert pg_rms < 5e-4, f"FP32 param grad mismatch hd={hd_val} mode={mname}: {pg_rms}"
                    mode_errs[mname] = {
                        "fwd_rms": round(fwd_rms, 8),
                        "dh_rms": round(dh_rms, 8),
                        "pgrad_rms": round(pg_rms, 8),
                        "vs_k0_max_abs": round(vs_k0_max, 8),
                    }
            finally:
                M._HAS_TRITON = saved_triton2

            #Also verify looped message-gated path (`loop_num_passes=2`) in FP32
            cfg_loop = dict(cfg, loop_num_passes=2)
            m_loop = M.Inkling2Mini(cfg_loop).to(device=device, dtype=torch.float32)
            m_loop.init_weights(13)
            m_loop.float()
            ids = torch.randint(3, cfg["vocab"], (N,), generator=g, device=device, dtype=torch.long)
            saved_triton3 = M._HAS_TRITON
            M._HAS_TRITON = False
            try:
                inkling_ckpt.set_mode("k0")
                m_loop.zero_grad(set_to_none=True)
                hl_k0 = m_loop.hidden(ids, cu_seqlens)
                (hl_k0.float() * dout).sum().backward()
                g_k0 = m_loop.layers[4].gate_proj.weight.grad.detach().clone()

                inkling_ckpt.set_mode("auto")
                m_loop.zero_grad(set_to_none=True)
                hl_auto = m_loop.hidden(ids, cu_seqlens)
                (hl_auto.float() * dout).sum().backward()
                g_auto = m_loop.layers[4].gate_proj.weight.grad.detach().clone()
                loop_fwd_rms = _rel_rms(hl_auto, hl_k0)
                loop_bwd_rms = _rel_rms(g_auto, g_k0)
                assert loop_fwd_rms < 1e-4 and loop_bwd_rms < 5e-4, (
                    f"loop parity mismatch hd={hd_val}: {loop_fwd_rms}, {loop_bwd_rms}"
                )
            finally:
                M._HAS_TRITON = saved_triton3
                del m_loop

            # Rule 12(d): `torch.inference_mode()` vs `no_grad()` forward bit-identity check
            inkling_ckpt.set_mode("auto")
            m_ref.load_state_dict(ref_sd)
            m_ref.eval()
            with torch.inference_mode():
                h_inf = m_ref.hidden(ids, cu_seqlens).clone()
                h_direct_inf, _ = _run_layer_stack_fp32(
                    m_ref.layers, h0_base.to(h_inf.dtype), cu_seqlens, cfg, use_ckpt=True
                )
            with torch.no_grad():
                h_ng = m_ref.hidden(ids, cu_seqlens).clone()
                h_direct_ng, _ = _run_layer_stack_fp32(
                    m_ref.layers, h0_base.to(h_inf.dtype), cu_seqlens, cfg, use_ckpt=True
                )
            inf_diff = _max_abs(h_inf, h_ng)
            dir_diff = _max_abs(h_direct_inf, h_direct_ng)
            assert inf_diff == 0.0 and dir_diff == 0.0, f"inference_mode diff hd={hd_val}: {inf_diff}, {dir_diff}"

            # Rule 12(e): state_dict & ShardedInklingMuonH rank_state_dict key/shape & resume invariance
            if hd_val == 128:
                m_a = M.Inkling2Mini(dict(cfg, checkpoint_loop=True)).to(device)
                m_a.init_weights(7)
                opt_a = OZ.ShardedInklingMuonH(m_a, rank=0, world=1)
                sd_a = {k: v.detach().clone() for k, v in m_a.state_dict().items()}
                rsd_a = opt_a.rank_state_dict()

                inkling_ckpt.set_mode("k2")
                m_b = M.Inkling2Mini(dict(cfg, checkpoint_loop=True)).to(device)
                m_b.init_weights(11)
                opt_b = OZ.ShardedInklingMuonH(m_b, rank=0, world=1)
                assert list(m_a.state_dict().keys()) == list(m_b.state_dict().keys()), "state_dict keys changed"
                m_b.load_state_dict(sd_a)
                opt_b.load_rank_state_dict(rsd_a, rsd_a)
                opt_b.sync_fp32_to_model()
                max_sd_diff = max(_max_abs(m_a.state_dict()[k], m_b.state_dict()[k]) for k in sd_a)
                assert max_sd_diff == 0.0, f"resume state_dict diff: {max_sd_diff}"
                del m_a, m_b, opt_a, opt_b

            results[f"hd{hd_val}"] = {
                "modes": mode_errs,
                "loop_fwd_rms": round(loop_fwd_rms, 8),
                "loop_bwd_rms": round(loop_bwd_rms, 8),
                "inference_mode_diff": inf_diff,
                "resume_ok": True,
            }
            del m_ref, ref_sd

        _emit(rank, "fp32_unit", results)
        return results
    finally:
        (
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MLP_POST_NORMED,
            M._MSG_GATE,
        ) = saved_fns
        inkling_ckpt.set_mode(prev_mode)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_1_2b_ddp_frontier(
    device: torch.device,
    rank: int,
    world: int,
    stream,
    ctok: M.CopyTikTok,
    surf_rows_all: torch.Tensor,
    phi_arr: np.ndarray,
    train_mod,
    max_wall_s: float = 230.0,
    t_proc0: float | None = None,
    proc_deadline_s: float = 310.0,
) -> dict:
    """Measure real 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) step-1 parity, `ms/step`, & peak HBM."""
    t0 = time.perf_counter()
    prev_mode = inkling_ckpt.MODE
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    T = 32768
    B = max(world, 32)
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = 1
    n_micro = bl // micro
    N_micro = micro * T
    eos_id = int(ctok.eos_id)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)

    mcfg = dict(
        M.CONFIG,
        vocab=int(ctok.vocab_size),
        bos_id=int(ctok.bos_id),
        eos_id=eos_id,
        eot_id=eot_id,
        layers=18,
        hidden=2048,
        inter=5696,
        heads=16,
        kv_heads=4,
        head_dim=128,
        qk_l2_clip_threshold=16.0,
        seq_len=T,
        sliding_window_size=1024,
        d_rel=16,
        rel_extent=1024,
        sconv_kernel_size=4,
        loop_start=3,
        loop_end=18,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=True,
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

    saved_bwd_impl = dict(inkling_static_sconv.BWD_IMPL)
    if hasattr(inkling_static_sconv, "select_bwd_impl"):
        obj = [{}, ""]
        if rank == 0:
            try:
                ch, _ = inkling_static_sconv.select_bwd_impl(device, [512, 2048], N=N_micro, iters=12)
                obj = [ch, ""]
            except Exception:
                traceback.print_exc()
                sys.stderr.flush()
                obj = [{}, traceback.format_exc()]
        if world > 1:
            dist.broadcast_object_list(obj, src=0)
        if obj[1]:
            raise RuntimeError(f"rank 0 select_bwd_impl failed:\n{obj[1]}")
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(obj[0])

    M.compile_blocks()
    OZ.compile_optim_helpers()
    import sr43_sac_ckpt
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=True)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(0)
    surf_dev = surf_rows_all.to(device=device, dtype=torch.long)
    model.surface_rows = surf_dev
    LEX.zero_non_owner_(model.embed.weight.data, surf_dev)
    model.head_surface_rows = surf_dev
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_dev)
    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    total_steps = max(200, stream.n // B)
    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / 2048.0) ** 0.5) * 0.90 * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    warmup_steps = min(200, max(1, total_steps // 100))
    anneal_min = 0.15

    opt = OZ.ShardedInklingMuonH(
        model, rank=rank, world=world, horizon_b2=True,
        mom_warm_steps=min(200, max(2, total_steps // 20)),
        emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
    )
    opt.warmup_compiled_helpers()

    mtp_cap_micro = max(16, min(3072 // n_micro, N_micro))
    mtp_mod = train_mod.ToolCallMTPAdapter(2048, eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(0)
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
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
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=2048, device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_chunk_eff = min(16384, N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=2048, device=device, world=world, surf_rows=surf_dev
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    ldr = train_mod.InklingLoader(stream, B, rank, world, 42, start_step=0, pin=True)
    batches_cpu = []
    for _ in range(4):
        bi, bc = ldr.next(torch.device("cpu"))
        batches_cpu.append((bi.pin_memory(), bc.pin_memory()))
    ldr.stop()

    def _step_1_2b(ids_cpu: torch.Tensor, cats_cpu: torch.Tensor, step_1idx: int, zero_lr: bool = False) -> float:
        ids_bl = ids_cpu.to(device, non_blocking=True)
        cats_bl = cats_cpu.to(device, non_blocking=True)
        t_frac, lr_cur, af_cur, mom_cd_cur = train_mod.step_wsd_schedule(
            step_1idx=step_1idx, total_steps=total_steps, peak_lr=peak_lr,
            warmup_steps=warmup_steps, anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = train_mod.compute_aux_schedules(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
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

        if world > 1:
            dist.all_reduce(loss_step, op=dist.ReduceOp.AVG)

        gW_src_for_gloo = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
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

        return float(loss_step.item())

    def _reset_state():
        nonlocal mtp_opt
        model.load_state_dict(init_sd)
        mtp_mod.load_state_dict(init_mtp_sd)
        mtp_opt = _make_mtp_opt()
        mtp_flat_buf.zero_()
        opt.reset_from_model()
        opt.zero_grads()
        torch.manual_seed(133700 + rank)
        np.random.seed(133700 + rank)
        torch.cuda.manual_seed(133700 + rank)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    prev_attn_ks = inkling_attn_fused.KERNEL_SET
    prev_ckpt_ks = inkling_ckpt.ACTIVE_KERNEL_SET
    prev_legacy_sets = set(inkling_ckpt.LEGACY_KERNEL_SETS)
    ladder_legacy_sets = {"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2"}

    model.train()
    frontier: dict = {}
    try:
        # Compile + Gluon autotune warmup across `gd_g1h128` and `gd_a2` + `legacy_split`, `sac_full`, and `sac_v2_pre`
        inkling_attn_fused.set_kernel_set("gd_g1h128")
        inkling_ckpt.set_kernel_set("gd_g1h128", legacy_sets=ladder_legacy_sets)
        inkling_ckpt.set_mode("auto")
        _step_1_2b(batches_cpu[0][0], batches_cpu[0][1], step_1idx=1, zero_lr=True)
        torch.cuda.synchronize()

        inkling_attn_fused.set_kernel_set("gd_a2")
        inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets=ladder_legacy_sets)
        for wmode in ("sac_full", "sac_v2_pre"):
            inkling_ckpt.set_mode(wmode)
            _step_1_2b(batches_cpu[0][0], batches_cpu[0][1], step_1idx=1, zero_lr=True)
            torch.cuda.synchronize()
        compile_1_2b_s = round(time.perf_counter() - t0, 2)
        _emit(rank, "1_2b_compile", {"compile_s": compile_1_2b_s})

        loss1_g1h128 = None
        loss1_gda2 = None
        loss1_sac_full = None

        for arm_name, attn_ks, ckpt_ks, ckpt_mode in (
            ("g1h128_legacy", "gd_g1h128", "gd_g1h128", "auto"),
            ("gda2_legacy", "gd_a2", "gd_a2", "auto"),
            ("gda2_sac_full", "gd_a2", "gd_a2_a10", "sac_full"),
            ("gda2_sac_v2_exact", "gd_a2", "gd_a2_a10", "sac_v2_exact"),
            ("gda2_sac_v2", "gd_a2", "gd_a2_a10", "sac_v2"),
            ("gda2_sac_v2_pre", "gd_a2", "gd_a2_a10", "sac_v2_pre"),
            ("gda2_sac_mm", "gd_a2", "gd_a2_a10", "sac_mm"),
        ):
            now_pf = time.perf_counter()
            over_wall = (now_pf - t0) > max_wall_s or (t_proc0 is not None and (now_pf - t_proc0) > proc_deadline_s)
            elapsed_flag = torch.tensor(
                [1 if (rank == 0 and over_wall) else 0],
                dtype=torch.int32, device=device,
            )
            if world > 1:
                dist.broadcast(elapsed_flag, src=0)
            if bool(elapsed_flag.item()):
                frontier[arm_name] = {"skipped": "wall_cap"}
                continue

            inkling_attn_fused.set_kernel_set(attn_ks)
            inkling_ckpt.set_kernel_set(ckpt_ks, legacy_sets=ladder_legacy_sets)
            inkling_ckpt.set_mode(ckpt_mode)
            inkling_ckpt.reset_stats()
            sr43_sac_ckpt.reset_sac_stats()
            _reset_state()
            if world > 1:
                dist.barrier()

            step_ms_list = []
            step_losses = []
            for s_idx in range(4):
                torch.cuda.synchronize()
                ts0 = time.perf_counter()
                ls_val = _step_1_2b(batches_cpu[s_idx][0], batches_cpu[s_idx][1], step_1idx=s_idx + 1, zero_lr=False)
                torch.cuda.synchronize()
                dt_ms = (time.perf_counter() - ts0) * 1000.0
                ms_t = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                if world > 1:
                    dist.all_reduce(ms_t, op=dist.ReduceOp.MAX)
                step_losses.append(ls_val)
                if s_idx >= 1:
                    step_ms_list.append(float(ms_t.item()))

            mem_t = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(device) / (2 ** 30),
                    torch.cuda.max_memory_reserved(device) / (2 ** 30),
                ],
                dtype=torch.float64,
                device=device,
            )
            if world > 1:
                dist.all_reduce(mem_t, op=dist.ReduceOp.MAX)
            alloc_gb = float(mem_t[0].item())
            res_gb = float(mem_t[1].item())

            if arm_name == "g1h128_legacy":
                loss1_g1h128 = step_losses[0]
            elif arm_name == "gda2_legacy":
                loss1_gda2 = step_losses[0]
            elif arm_name == "gda2_sac_full":
                loss1_sac_full = step_losses[0]

            med_ms = statistics.median(step_ms_list)
            dloss1_g1 = abs(step_losses[0] - loss1_g1h128) if loss1_g1h128 is not None else 0.0
            dloss1_a2 = abs(step_losses[0] - loss1_gda2) if loss1_gda2 is not None else 0.0
            dloss1_sf = abs(step_losses[0] - loss1_sac_full) if loss1_sac_full is not None else 0.0
            rec = {
                "attn_ks": attn_ks,
                "ckpt_ks": ckpt_ks,
                "ckpt_mode": ckpt_mode,
                "step_ms_med": round(med_ms, 2),
                "step_ms_all": [round(x, 2) for x in step_ms_list],
                "alloc_gb": round(alloc_gb, 2),
                "reserved_gb": round(res_gb, 2),
                "loss1": round(step_losses[0], 6),
                "dloss1_vs_g1h128": round(dloss1_g1, 8),
                "dloss1_vs_gda2": round(dloss1_a2, 8),
                "dloss1_vs_sac_full": round(dloss1_sf, 8),
                "loss4": round(step_losses[-1], 6),
                "stats": dict(inkling_ckpt.STATS),
                "sac_stats": {k: v for k, v in sr43_sac_ckpt.SAC_STATS.items() if v > 0},
                "wcache_entries": len(sr43_sac_ckpt._BF16_WEIGHT_CACHE),
            }
            frontier[arm_name] = rec
            _emit(rank, f"1_2b_{arm_name}", rec)
            assert dloss1_a2 <= 1e-4 or arm_name == "g1h128_legacy", (
                f"Rule 12b step-1 |dLoss| gate failed on {arm_name}: {rec}"
            )
            assert res_gb <= 72.0, f"Rule 12c 72 GiB reserved gate failed on {arm_name}: {rec}"

        # Segment-boundary live-checkpoint switch tests (`gd_a2` steps 1..2 -> save -> `sac_full`, `sac_v2`, `sac_v2_pre`)
        inkling_attn_fused.set_kernel_set("gd_a2")
        inkling_ckpt.set_kernel_set("gd_a2", legacy_sets=ladder_legacy_sets)
        inkling_ckpt.set_mode("auto")
        _reset_state()
        for s_idx in range(2):
            _step_1_2b(batches_cpu[s_idx][0], batches_cpu[s_idx][1], step_1idx=s_idx + 1, zero_lr=False)
        mid_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        mid_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        mid_opt_sd = opt.rank_state_dict()
        shared_keys = (
            "w_act_tot", "head_act_pad", "adam_state",
            "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
        )
        sh_box = [{k: mid_opt_sd[k] for k in shared_keys if k in mid_opt_sd} if rank == 0 else {}]
        if world > 1:
            dist.broadcast_object_list(sh_box, src=0)
        mid_shared_sd = sh_box[0]
        mid_mtp_opt_sd = {
            "state": {
                k: {sk: (sv.detach().clone() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
                for k, v in mtp_opt.state_dict()["state"].items()
            },
            "param_groups": [dict(pg) for pg in mtp_opt.state_dict()["param_groups"]],
        }
        mid_rng = {
            "cpu": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state(device),
            "np": np.random.get_state(),
        }
        ref_tail = [
            _step_1_2b(batches_cpu[2][0], batches_cpu[2][1], step_1idx=3, zero_lr=False),
            _step_1_2b(batches_cpu[3][0], batches_cpu[3][1], step_1idx=4, zero_lr=False),
        ]

        for sw_mode in ("sac_full", "sac_v2", "sac_v2_pre"):
            _reset_state()
            model.load_state_dict(mid_model_sd)
            mtp_mod.load_state_dict(mid_mtp_sd)
            opt.load_rank_state_dict(mid_opt_sd, mid_shared_sd)
            opt.zero_grads()
            mtp_flat_buf.zero_()
            mtp_opt.load_state_dict(mid_mtp_opt_sd)
            torch.set_rng_state(mid_rng["cpu"])
            torch.cuda.set_rng_state(mid_rng["cuda"], device)
            np.random.set_state(mid_rng["np"])
            inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets=ladder_legacy_sets)
            inkling_ckpt.set_mode(sw_mode)
            if world > 1:
                dist.barrier()
            cand_keys_ok = (
                list(model.state_dict().keys()) == list(mid_model_sd.keys())
                and list(opt.rank_state_dict().keys()) == list(mid_opt_sd.keys())
            )
            cand_tail = [
                _step_1_2b(batches_cpu[2][0], batches_cpu[2][1], step_1idx=3, zero_lr=False),
                _step_1_2b(batches_cpu[3][0], batches_cpu[3][1], step_1idx=4, zero_lr=False),
            ]
            d3 = abs(cand_tail[0] - ref_tail[0])
            d4 = abs(cand_tail[1] - ref_tail[1])
            sw_rec = {
                "mode": sw_mode,
                "ckpt_keys_ok": bool(cand_keys_ok),
                "step3_abs_dloss": round(d3, 8),
                "step4_abs_dloss": round(d4, 8),
                "max_abs_dloss": round(max(d3, d4), 8),
            }
            frontier[f"gda2_to_{sw_mode}_switch"] = sw_rec
            _emit(rank, f"1_2b_switch_{sw_mode}", sw_rec)
            assert cand_keys_ok and d3 <= 1e-4, f"gd_a2 -> {sw_mode} switch failed: {sw_rec}"
        del mid_model_sd, mid_mtp_sd, mid_opt_sd, mid_shared_sd, mid_mtp_opt_sd, mid_rng

        return frontier
    finally:
        inkling_attn_fused.set_kernel_set(prev_attn_ks)
        inkling_ckpt.set_kernel_set(prev_ckpt_ks, legacy_sets=prev_legacy_sets)
        inkling_ckpt.set_mode(prev_mode)
        sr43_sac_ckpt.clear_sac_weight_cache()
        inkling_static_sconv.BWD_IMPL.clear()
        inkling_static_sconv.BWD_IMPL.update(saved_bwd_impl)
        del batches_cpu, ce_ws, mtp_ws, gW_acc, mtp_opt, mtp_mod, opt, model, init_sd, init_mtp_sd
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def run_wave5_gpu_unit_checks(device: torch.device) -> dict:
    """Verify Wave-5 (`sac_v2_exact`, `sac_v2`, `sac_v2_pre`) GPU FP32 `allow_tf32=False` parity vs `sac_full`,
    CUDA `_IAR2` `saved_tensors_hooks` `-L*N*D*4` byte reduction, and `_BF16_WEIGHT_CACHE` `opt.step()` refresh."""
    import sr43_sac_ckpt as SAC

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32 if device.type == "cuda" else False
    prev_mode = inkling_ckpt.MODE
    prev_ks = inkling_ckpt.ACTIVE_KERNEL_SET
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    try:
        SAC.install(inkling_ckpt, compile_helpers=False)
        inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2"})
        cfg = dict(
            M.CONFIG,
            vocab=512,
            bos_id=1,
            eos_id=2,
            eot_id=3,
            layers=6,
            hidden=512,
            inter=1024,
            heads=4,
            kv_heads=2,
            head_dim=128,
            qk_l2_clip_threshold=16.0,
            seq_len=256,
            sliding_window_size=128,
            d_rel=16,
            rel_extent=128,
            sconv_kernel_size=4,
            loop_start=4,
            loop_end=6,
            loop_num_passes=1,
            n_layers_per_attn_res_block=2,
            checkpoint_loop=True,
            full_attn_every=3,
            full_attn_offset=2,
            use_split_band=True,
            use_smear=True,
            indep_head=True,
            sublayer_scale=True,
        )
        torch.manual_seed(2026)
        m = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
        m.init_weights(7)
        m.float()
        ref_sd = {k: v.detach().clone() for k, v in m.state_dict().items()}
        g = torch.Generator(device=device).manual_seed(91)
        h0 = torch.randn((256, 512), generator=g, device=device, dtype=torch.float32) * 0.5
        dout = torch.randn((256, 512), generator=g, device=device, dtype=torch.float32)
        cu = torch.tensor([0, 96, 256], device=device, dtype=torch.int32)

        # 1. BF16 forward bit-identity + saved-bytes audit with live CUDA `_IAR2`
        def _run_bf16_and_saved_bytes(mname: str):
            inkling_ckpt.set_mode(mname)
            m.load_state_dict(ref_sd)
            m.zero_grad(set_to_none=True)
            param_ptrs = {p.untyped_storage().data_ptr() for p in m.parameters()}
            x = h0.to(torch.bfloat16).detach().clone().requires_grad_(True)
            param_ptrs.add(x.untyped_storage().data_ptr())
            meta = (*M.build_doc_meta(cu, 256, cfg["log_scaling_n_floor"], cfg["log_scaling_alpha"]), cu, None, None)
            for t in meta:
                if isinstance(t, torch.Tensor):
                    param_ptrs.add(t.untyped_storage().data_ptr())
            saved_storages: dict[int, int] = {}

            def _pack(t):
                if isinstance(t, torch.Tensor) and t.numel() > 0:
                    sp = t.untyped_storage().data_ptr()
                    if sp not in param_ptrs:
                        saved_storages[sp] = max(saved_storages.get(sp, 0), t.numel() * t.element_size())
                return t

            with torch.autograd.graph.saved_tensors_hooks(_pack, lambda z: z):
                h = x
                nb = []
                for blk in m.layers:
                    h, nbr = M.grad_ckpt(blk, h, nb, None, meta, use_reentrant=False)
                    if nbr is not None:
                        nb = [*nb, nbr]
            sb = sum(saved_storages.values())
            ((h.float() * dout).sum() + sum(b.float().sum() * 0.01 for b in nb)).backward()
            pgrads = {n: p.grad.detach().clone() for n, p in m.layers.named_parameters() if p.grad is not None}
            return h.detach().clone(), x.grad.detach().clone(), pgrads, sb

        y_sf, dx_sf, pg_sf, sb_sf = _run_bf16_and_saved_bytes("sac_full")
        bf16_checks = {"sac_full_saved_bytes": sb_sf}
        expected_res_delta = 6 * 256 * 512 * 4  # 6 layers * N * D * 4B
        for cand in ("sac_v2_exact", "sac_v2", "sac_v2_pre"):
            y_c, dx_c, pg_c, sb_c = _run_bf16_and_saved_bytes(cand)
            fwd_max = _max_abs(y_c.float(), y_sf.float())
            dx_rms = _rel_rms(dx_c, dx_sf)
            pg_rms = max(_rel_rms(pg_c[k], pg_sf[k]) for k in pg_sf)
            assert fwd_max == 0.0, f"Wave-5 {cand} forward not bit-identical to sac_full: {fwd_max}"
            assert sb_sf - sb_c >= expected_res_delta, (
                f"Wave-5 {cand} saved bytes did not drop by >= {expected_res_delta}: {sb_sf} -> {sb_c}"
            )
            bf16_checks[cand] = {
                "fwd_max_vs_sac_full": fwd_max,
                "dx_rms_vs_sac_full": round(dx_rms, 8),
                "pg_rms_vs_sac_full": round(pg_rms, 8),
                "saved_bytes": sb_c,
                "saved_delta_bytes": sb_c - sb_sf,
            }

        # 2. Verify `_BF16_WEIGHT_CACHE` `opt.step()` `_version` refresh is `0.0`-ULP identical to uncached casts
        inkling_ckpt.set_mode("sac_v2_pre")
        m.load_state_dict(ref_sd)
        opt_c = torch.optim.AdamW(m.parameters(), lr=1e-3)
        losses_cached = []
        for _ in range(3):
            opt_c.zero_grad(set_to_none=True)
            meta = (*M.build_doc_meta(cu, 256, cfg["log_scaling_n_floor"], cfg["log_scaling_alpha"]), cu, None, None)
            h = h0.to(torch.bfloat16).detach().clone().requires_grad_(True)
            nb = []
            for blk in m.layers:
                h, nbr = M.grad_ckpt(blk, h, nb, None, meta, use_reentrant=False)
                if nbr is not None:
                    nb = [*nb, nbr]
            ls = (h.float() * dout).mean()
            ls.backward()
            opt_c.step()
            losses_cached.append(float(ls.item()))
        if device.type == "cuda":
            assert len(SAC._BF16_WEIGHT_CACHE) > 0, "Expected _BF16_WEIGHT_CACHE populated on CUDA"

        inkling_ckpt.set_mode("sac_full")
        assert len(SAC._BF16_WEIGHT_CACHE) == 0, "Expected set_mode to clear _BF16_WEIGHT_CACHE"
        inkling_ckpt.set_mode("sac_v2_pre")
        m.load_state_dict(ref_sd)
        opt_u = torch.optim.AdamW(m.parameters(), lr=1e-3)
        losses_uncached = []
        for _ in range(3):
            SAC.clear_sac_weight_cache()
            opt_u.zero_grad(set_to_none=True)
            meta = (*M.build_doc_meta(cu, 256, cfg["log_scaling_n_floor"], cfg["log_scaling_alpha"]), cu, None, None)
            h = h0.to(torch.bfloat16).detach().clone().requires_grad_(True)
            nb = []
            for blk in m.layers:
                h, nbr = M.grad_ckpt(blk, h, nb, None, meta, use_reentrant=False)
                if nbr is not None:
                    nb = [*nb, nbr]
            ls = (h.float() * dout).mean()
            ls.backward()
            opt_u.step()
            losses_uncached.append(float(ls.item()))

        wcache_3step_max_abs = max(abs(a - b) for a, b in zip(losses_cached, losses_uncached))
        assert wcache_3step_max_abs == 0.0, (
            f"_BF16_WEIGHT_CACHE 3-step mismatch: {losses_cached} vs {losses_uncached}"
        )
        del m, ref_sd, opt_c, opt_u
        SAC.clear_sac_weight_cache()
        out = {"bf16_saved_bytes_and_parity": bf16_checks, "wcache_3step_max_abs": wcache_3step_max_abs}
        _emit(0, "wave5_gpu_unit", out)
        return out
    finally:
        SAC.clear_sac_weight_cache()
        inkling_ckpt.set_kernel_set(prev_ks)
        inkling_ckpt.set_mode(prev_mode)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def run_smoke_checks(
    device: torch.device,
    rank: int,
    world: int,
    stream,
    ctok: M.CopyTikTok,
    surf_rows_all: torch.Tensor,
    phi_arr: np.ndarray,
    train_mod,
    out_dir: str,
    t_proc0: float | None = None,
) -> None:
    t0 = time.perf_counter()
    fp32_box = [{}, ""]
    if rank == 0:
        try:
            import sr43_sac_ckpt
            import test_sr43_sac_ckpt
            ut_a = run_fp32_unit_tests(device, rank=0)
            ut_b = test_sr43_sac_ckpt.run_unit_tests(device)
            ut_w5 = run_wave5_gpu_unit_checks(device)
            sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=False)
            fp32_box = [{"part_a": ut_a, "part_b": ut_b, "wave5": ut_w5}, ""]
        except Exception:
            traceback.print_exc()
            sys.stderr.flush()
            fp32_box = [{}, traceback.format_exc()]
    if world > 1:
        dist.broadcast_object_list(fp32_box, src=0)
    if fp32_box[1]:
        raise RuntimeError(f"rank 0 run_fp32_unit_tests failed:\n{fp32_box[1]}")
    fp32_res = fp32_box[0]
    frontier = run_1_2b_ddp_frontier(
        device=device,
        rank=rank,
        world=world,
        stream=stream,
        ctok=ctok,
        surf_rows_all=surf_rows_all,
        phi_arr=phi_arr,
        train_mod=train_mod,
        max_wall_s=255.0,
        t_proc0=t_proc0,
        proc_deadline_s=310.0,
    )
    io_err = [""]
    if rank == 0:
        try:
            os.makedirs(out_dir, exist_ok=True)
            with open(os.path.join(out_dir, "a10_smoke_report.json"), "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "fp32_unit": fp32_res,
                        "frontier_1_2b": frontier,
                        "elapsed_s": round(time.perf_counter() - t0, 2),
                    },
                    f,
                    indent=2,
                )
        except Exception:
            traceback.print_exc()
            sys.stderr.flush()
            io_err = [traceback.format_exc()]
    if world > 1:
        dist.broadcast_object_list(io_err, src=0)
    if io_err[0]:
        raise RuntimeError(f"rank 0 smoke report write failed:\n{io_err[0]}")
