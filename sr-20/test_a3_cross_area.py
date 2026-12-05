#!/usr/bin/env python3
"""Cross-area composability test: A3 v2 (Part A + Part B v2 + Part C) x A10 Wave-3 x A11."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("TRITON_INTERPRET", "1")
os.environ.setdefault("SR20_FORCE_CPU_SLICE", "1")

import numpy as np
import torch


def _extract_git_file(repo: str, spec: str, dst: str) -> None:
    data = subprocess.check_output(["git", "-C", repo, "show", spec])
    with open(dst, "wb") as f:
        f.write(data)


def main() -> None:
    sub_dir = sys.argv[1] if len(sys.argv) > 1 else "/workspace/a3_v3_prod"
    repo = "/dev/shm/sr20_forum_git"
    tmp = tempfile.mkdtemp(prefix="sr20_xarea_", dir="/dev/shm")
    try:
        for fn in os.listdir(sub_dir):
            src = os.path.join(sub_dir, fn)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(tmp, fn))

        # Overlay Area A10 Wave-3 (`inkling_ckpt.py` + `sr43_sac_ckpt.py`)
        for fn in ("inkling_ckpt.py", "sr43_sac_ckpt.py"):
            _extract_git_file(
                repo,
                f"origin/sr-42/kernel-a10-selective-ckpt:sr-42/a10_wave3_prod/{fn}",
                os.path.join(tmp, fn),
            )

        # Overlay Area A11 (`inkling_static_sconv.py`, `sr62_a11_pipeline.py`, `sr63_cuda_graphs.py`)
        for fn in ("inkling_static_sconv.py", "sr62_a11_pipeline.py", "sr63_cuda_graphs.py"):
            _extract_git_file(
                repo,
                f"origin/sr-63/kernel-a11-cudagraphs:sr-63/a11_abc_unified_prod/{fn}",
                os.path.join(tmp, fn),
            )

        sys.path.insert(0, tmp)
        import model as M
        import inkling_attn_fused as IAF
        import inkling_ckpt as IC
        import sr20_full_attn_bwd as SR20
        import sr46_a3_inplace_fusions as SR46
        import sr62_a11_pipeline as A11
        import sr63_cuda_graphs as CG

        assert SR46.USE_V2 is True, "expected Part B v2 enabled"

        # Enable A3 in-place far field + Part B v2 + Part C on CPU via dense Hopper mock
        class MockFA3:
            @staticmethod
            def _flash_attn_forward(
                q, k, v, kn, vn, qv, out_, cu_q, cu_k, cu_kn, sq, sk, mq, mk,
                *rest, causal=True, window_size_left=-1, **kw
            ):
                is_4d = q.ndim == 4
                q3, k3, v3 = (q[0], k[0], v[0]) if is_4d else (q, k, v)
                n_tok, h, hd = q3.shape
                rep = h // k3.shape[1]
                cu_q_l = [0, n_tok] if is_4d else cu_q.tolist()
                cu_k_l = [0, n_tok] if is_4d else cu_k.tolist()
                b_cnt = len(cu_k_l) - 1
                sq_l = [n_tok] if is_4d else ([cu_q_l[i + 1] - cu_q_l[i] for i in range(b_cnt)] if sq is None else sq.tolist())
                o = torch.zeros_like(q3, dtype=torch.float32)
                lse = torch.full((h, n_tok), float("-inf"), dtype=torch.float32)
                for b in range(b_cnt):
                    u = int(sq_l[b])
                    if u <= 0:
                        continue
                    qs = q3[cu_q_l[b] : cu_q_l[b] + u].float()
                    ks = k3[cu_k_l[b] : cu_k_l[b] + u].float().repeat_interleave(rep, 1)
                    vs = v3[cu_k_l[b] : cu_k_l[b] + u].float().repeat_interleave(rep, 1)
                    sc = torch.einsum("qhd,khd->hqk", qs, ks) * (hd ** -0.5)
                    lag = torch.arange(u)[:, None] - torch.arange(u)[None, :]
                    bad = lag < 0
                    if window_size_left >= 0:
                        bad = bad | (lag > window_size_left)
                    sc = sc.masked_fill(bad, float("-inf"))
                    lse[:, cu_q_l[b] : cu_q_l[b] + u] = torch.logsumexp(sc, -1)
                    o[cu_q_l[b] : cu_q_l[b] + u] = torch.einsum("hqk,khd->qhd", torch.softmax(sc, -1), vs)
                o_out = o.to(q3.dtype)
                return (o_out.unsqueeze(0), lse.unsqueeze(0)) if is_4d else (o_out, lse)

            @staticmethod
            def _flash_attn_backward(
                do, q, k, v, out, lse, cu_q, cu_k, sq, sk, mq, mk, dq, dk, dv,
                *rest, **kw
            ):
                window_size_left = rest[2] if len(rest) > 2 else kw.get("window_size_left", -1)
                with torch.enable_grad():
                    is_4d = q.ndim == 4
                    do3, q3, k3, v3 = (do[0], q[0], k[0], v[0]) if is_4d else (do, q, k, v)
                    n_tok, h, hd = q3.shape
                    rep = h // k3.shape[1]
                    cu_q_l = [0, n_tok] if is_4d else cu_q.tolist()
                    cu_k_l = [0, n_tok] if is_4d else cu_k.tolist()
                    b_cnt = len(cu_k_l) - 1
                    sq_l = [n_tok] if is_4d else ([cu_q_l[i + 1] - cu_q_l[i] for i in range(b_cnt)] if sq is None else sq.tolist())
                    dq3 = dq[0] if is_4d else dq
                    dk3 = dk[0] if is_4d else dk
                    dv3 = dv[0] if is_4d else dv
                    dq3.zero_()
                    dk3.zero_()
                    dv3.zero_()
                    for b in range(b_cnt):
                        u = int(sq_l[b])
                        if u <= 0:
                            continue
                        qs = q3[cu_q_l[b] : cu_q_l[b] + u].detach().float().requires_grad_(True)
                        ks = k3[cu_k_l[b] : cu_k_l[b] + u].detach().float().requires_grad_(True)
                        vs = v3[cu_k_l[b] : cu_k_l[b] + u].detach().float().requires_grad_(True)
                        kr = ks.repeat_interleave(rep, 1)
                        vr = vs.repeat_interleave(rep, 1)
                        sc = torch.einsum("qhd,khd->hqk", qs, kr) * (hd ** -0.5)
                        lag = torch.arange(u)[:, None] - torch.arange(u)[None, :]
                        bad = lag < 0
                        if window_size_left >= 0:
                            bad = bad | (lag > window_size_left)
                        sc = sc.masked_fill(bad, float("-inf"))
                        lse_f = lse[0, :, cu_q_l[b] : cu_q_l[b] + u] if is_4d else lse[:, cu_q_l[b] : cu_q_l[b] + u]
                        delta_f = (do3[cu_q_l[b] : cu_q_l[b] + u].float() * (out[0] if is_4d else out)[cu_q_l[b] : cu_q_l[b] + u].float()).sum(-1).transpose(0, 1)
                        probs = torch.exp(sc - lse_f.float().unsqueeze(-1))
                        dp = torch.einsum("qhd,khd->hqk", do3[cu_q_l[b] : cu_q_l[b] + u].float(), vr)
                        ds_mat = probs * (dp - delta_f.unsqueeze(-1))
                        ((probs.detach() * dp).sum() + (ds_mat.detach() * sc).sum()).backward()
                        dq3[cu_q_l[b] : cu_q_l[b] + u] = qs.grad.to(dq3.dtype)
                        dk3[cu_k_l[b] : cu_k_l[b] + u] = ks.grad.to(dk3.dtype)
                        dv3[cu_k_l[b] : cu_k_l[b] + u] = vs.grad.to(dv3.dtype)

        def _dense_band_fwd(q, k, v, r, P, sinks_f, ds, de, sl, w, rel):
            N, H, HD = q.shape
            rep = H // k.shape[1]
            idx = torch.arange(N)
            dist_m = idx[:, None] - idx[None, :]
            valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0)
            if sl:
                valid = valid & (dist_m < w)
            rl = torch.einsum("nhc,tc->hnt", r.float(), P.float())
            lag_c = dist_m.clamp(0, rel - 1)
            bias = rl[:, idx[:, None], lag_c]
            sc = torch.einsum("qhd,khd->hqk", q.float(), k.float().repeat_interleave(rep, 1)) * (HD ** -0.5) + bias
            sc = sc.masked_fill(~valid[None, :, :], float("-inf"))
            sc_sink = torch.cat([sc, sinks_f.float().transpose(0, 1).unsqueeze(-1)], dim=-1)
            lse = torch.logsumexp(sc_sink, dim=-1).transpose(0, 1).contiguous()
            probs = torch.softmax(sc_sink, dim=-1)[..., :-1]
            out = torch.einsum("hqk,khd->qhd", probs, v.float().repeat_interleave(rep, 1)).to(q.dtype)
            return out, lse

        def _dense_band_bwd(do, q, k, v, r, P, lse, delta, ds, de, sl, w, rel):
            with torch.enable_grad():
                N, H, HD = q.shape
                KV = k.shape[1]
                rep = H // KV
                idx = torch.arange(N)
                dist_m = idx[:, None] - idx[None, :]
                valid = (idx[None, :] >= ds[:, None]) & (idx[None, :] < de[:, None]) & (dist_m >= 0)
                if sl:
                    valid = valid & (dist_m < w)
                qd = q.detach().float().requires_grad_(True)
                kd = k.detach().float().requires_grad_(True)
                vd = v.detach().float().requires_grad_(True)
                rd = r.detach().float().requires_grad_(True)
                Pd = P.detach().float().requires_grad_(True)
                rl = torch.einsum("nhc,tc->hnt", rd, Pd)
                lag_c = dist_m.clamp(0, rel - 1)
                bias = rl[:, idx[:, None], lag_c]
                sc = torch.einsum("qhd,khd->hqk", qd, kd.repeat_interleave(rep, 1)) * (HD ** -0.5) + bias
                sc = sc.masked_fill(~valid[None, :, :], float("-inf"))
                probs = torch.exp(sc - lse.float().transpose(0, 1).unsqueeze(-1))
                dp = torch.einsum("qhd,khd->hqk", do.float(), vd.repeat_interleave(rep, 1))
                ds_mat = probs * (dp - delta.float().transpose(0, 1).unsqueeze(-1))
                loss_sur = (probs.detach() * dp).sum() + (ds_mat.detach() * sc).sum()
                loss_sur.backward()
                return (
                    qd.grad.to(q.dtype),
                    kd.grad.to(k.dtype),
                    vd.grad.to(v.dtype),
                    rd.grad.to(r.dtype),
                    Pd.grad.float(),
                )

        IAF._far_backend = lambda qf: MockFA3
        IAF.InklingAttnFused._hopper_active = True
        IAF.InklingAttnFused.GL_FWD = True
        IAF.InklingAttnFused.SPLIT_FAR = True
        IAF.InklingAttnFused.FAR_INPLACE = True
        IAF.InklingAttnFused.A3_PARTB_FUSED = True
        IAF._band_fwd = _dense_band_fwd
        IAF._band_bwd = _dense_band_bwd
        SR20._FORCE_EXEC_FOR_TEST = True

        # Route `M._attn_call` through `IAF.inkling_attn_fused` on CPU so A3 v2 (Part A + Part B v2 Triton + Part C)
        # genuinely executes inside both A10 Wave-3 checkpointing and A11 GraphedTrunkEngine Super-Segments!
        _orig_attn_call = M._attn_call

        def _fused_cpu_attn_call(blk, q, k, v, rel_states, sinks, meta):
            return IAF.inkling_attn_fused(
                q, k, v, rel_states, blk.rel_proj.weight, sinks,
                meta[0], meta[1], blk.is_sliding, blk.window, blk.rel_ext, meta[6], meta[8],
            )

        # Patch M with A10 Wave-3 (`IC.patch(M)`) + A4 sconv before running Part 1 and Part 2
        import inkling_sconv as IS
        import inkling_static_sconv as ISS
        import optim_zero1 as OZ

        IS.patch(M)
        ISS._use_triton = lambda x: x.is_cuda
        ISS.patch(M)
        IC.patch(M)

        # 1. Test A3 v2 + A10 Wave-3 (`checkpoint_loop="split"` and `checkpoint_loop=True` / `dispatch_block`)
        for hd in (64, 128):
            cfg_ref = dict(
                M.CONFIG,
                vocab=128,
                eos_id=2,
                layers=4,
                hidden=2 * hd,
                inter=2 * hd,
                heads=4,
                kv_heads=2,
                head_dim=hd,
                d_rel=16,
                loop_start=0,
                loop_end=4,
                loop_num_passes=1,
                n_layers_per_attn_res_block=2,
                full_attn_every=4,
                full_attn_offset=3,
                sliding_window_size=16,
                rel_extent=16,
                log_scaling_n_floor=16,
                seq_len=128,
                checkpoint_loop=False,
                emb_drop=0.0,
            )
            torch.manual_seed(100 + hd)
            M._attn_call = _orig_attn_call
            m_ref = M.Inkling2Mini(cfg_ref)
            m_ref.init_weights(seed=42)
            m_ref = m_ref.to(torch.float32)
            sd = {k: v.detach().clone() for k, v in m_ref.state_dict().items()}

            ids_2d = torch.randint(4, 120, (2, 32), dtype=torch.long)
            ids_2d[0, 10] = 2  # multi-doc EOS with doc1 len 22 > rel_ext 16 (active far field!)
            ids_1d = ids_2d.reshape(-1)
            cu, mx = M.doc_boundaries(ids_2d, eos_id=2)
            g_out = torch.randn(64, 2 * hd)

            h_ref = m_ref.hidden(ids_1d, cu, mx)
            (h_ref * g_out).sum().backward()
            g_ref = {k: p.grad.detach().clone() for k, p in m_ref.named_parameters() if p.grad is not None}

            M._attn_call = _fused_cpu_attn_call
            m_a3 = M.Inkling2Mini(cfg_ref).to(torch.float32)
            m_a3.load_state_dict(sd)
            h_a3 = m_a3.hidden(ids_1d, cu, mx)
            (h_a3 * g_out).sum().backward()
            g_a3 = {k: p.grad.detach().clone() for k, p in m_a3.named_parameters() if p.grad is not None}
            fwd_ref_diff = (h_a3 - h_ref).abs().max().item()
            bwd_trunk_diff = max(
                (g_a3[k] - g_ref[k]).abs().max().item()
                for k in g_a3
                if k.startswith("layers.")
            )
            assert fwd_ref_diff < 1e-5 and bwd_trunk_diff < 1e-4, (
                f"A3v2 vs ref mismatch hd={hd}: fwd={fwd_ref_diff:.2e} bwd_trunk={bwd_trunk_diff:.2e}"
            )

            for ckpt_mode in ("split", True):
                cfg_c = dict(cfg_ref, checkpoint_loop=ckpt_mode)
                m_c = M.Inkling2Mini(cfg_c).to(torch.float32)
                m_c.load_state_dict(sd)
                h_c = m_c.hidden(ids_1d, cu, mx)
                (h_c * g_out).sum().backward()
                fwd_diff = (h_c - h_a3).abs().max().item()
                bwd_diff = max(
                    (p.grad - g_a3[k]).abs().max().item()
                    for k, p in m_c.named_parameters()
                    if p.grad is not None
                )
                assert fwd_diff == 0.0 and bwd_diff == 0.0, (
                    f"A3xA10 bit-exact ckpt mismatch hd={hd} ckpt={ckpt_mode}: fwd={fwd_diff:.2e} bwd={bwd_diff:.2e}"
                )

            with torch.inference_mode():
                m_inf = M.Inkling2Mini(cfg_ref).to(torch.float32)
                m_inf.load_state_dict(sd)
                h_inf = m_inf.eval().hidden(ids_1d.clone(), cu.clone(), mx)
                assert (h_inf - h_ref).abs().max().item() < 1e-5

        print("[PASS] A3 v2 x A10 Wave-3 (hd=64 & hd=128, split + SAC ckpt + inference_mode)", flush=True)

        # 2. Test A3 v2 + A11 (`attach_preseed_from_cu_np` + `StaticTrunkMeta.refresh` + `GraphedTrunkEngine` dryrun)
        M._attn_call = _fused_cpu_attn_call
        A11.ENABLED = True
        cfg_a11 = dict(
            M.CONFIG,
            vocab=128,
            eos_id=2,
            layers=4,
            hidden=128,
            inter=96,
            heads=2,
            kv_heads=1,
            head_dim=64,
            d_rel=16,
            loop_start=1,
            loop_end=4,
            loop_num_passes=1,
            n_layers_per_attn_res_block=3,
            full_attn_every=4,
            full_attn_offset=3,
            sliding_window_size=64,
            rel_extent=64,
            log_scaling_n_floor=64,
            seq_len=192,
            checkpoint_loop=False,
            emb_drop=0.0,
        )
        M._attn_call = _orig_attn_call
        m_a11 = M.Inkling2Mini(cfg_a11).to(dtype=torch.float32)
        m_a11.init_weights(seed=77)
        sd_a11 = {k: v.detach().clone() for k, v in m_a11.state_dict().items()}

        m_gr = M.Inkling2Mini(cfg_a11).to(dtype=torch.float32)
        m_gr.load_state_dict(sd_a11)

        opt_eager = OZ.ShardedInklingMuonH(m_a11, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
        opt_gr = OZ.ShardedInklingMuonH(m_gr, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
        M._attn_call = _fused_cpu_attn_call
        eng = CG.GraphedTrunkEngine(M, m_gr, opt_gr, N_micro=192, eos_id=2)
        opt_eager.zero_grads()
        opt_gr.zero_grads()

        # Use (2, 96) with EOS at [0, 20] -> doc lengths [21, 75, 96], so two docs exceed rel_ext=64 (far_mx=32, tot=43)!
        ids_np = np.random.default_rng(123).integers(4, 120, size=(2, 96), dtype=np.int64)
        ids_np[0, 20] = 2
        cu_np, mx_np = A11.cu_seqlens_and_max_np(ids_np, eos_id=2)
        ids_t = torch.from_numpy(ids_np).reshape(-1)
        cu_ps = torch.from_numpy(cu_np)
        A11.attach_preseed_from_cu_np(cu_np, cu_ps, 192, window=64, rel_ext=64)

        M._attn_call = _orig_attn_call
        h_eager = m_a11.hidden(ids_t, cu_ps, mx_np)
        g11 = torch.randn_like(h_eager)
        (h_eager * g11).sum().backward()

        M._attn_call = _fused_cpu_attn_call
        cu_ps2 = torch.from_numpy(cu_np)
        A11.attach_preseed_from_cu_np(cu_np, cu_ps2, 192, window=64, rel_ext=64)
        h_gr = eng.run_eager_segments(ids_t, cu_ps2)
        in_grads = torch.autograd.grad(
            (h_gr * g11).sum(),
            tuple(p for p in m_gr.parameters() if p.requires_grad),
            only_inputs=True,
            allow_unused=True,
        )
        for p, g in zip((p for p in m_gr.parameters() if p.requires_grad), in_grads):
            if g is not None and id(p) in eng._param_grad_map:
                eng._param_grad_map[id(p)].add_(g.float())
        f_diff = (h_gr.float() - h_eager.float()).abs().max().item()
        b_trunk_diff = max(
            (p1.grad.float() - p2.grad.float()).abs().max().item()
            for (n1, p1), (n2, p2) in zip(m_a11.named_parameters(), m_gr.named_parameters())
            if n1.startswith("layers.") and p1.grad is not None and p2.grad is not None and id(p2) in eng._param_grad_map
        )
        assert f_diff < 1e-5 and b_trunk_diff < 1e-4, (
            f"A3xA11 vs ref mismatch: fwd={f_diff:.2e} bwd_trunk={b_trunk_diff:.2e}"
        )

        # Also verify `eng.capture(..., _dryrun_cpu_capture=True)` + `eng.run_hidden(...)` is 0.0 bit-exact to eager A3 v2!
        opt_eager.zero_grads()
        M._attn_call = _fused_cpu_attn_call
        cu_ps_e = torch.from_numpy(cu_np)
        A11.attach_preseed_from_cu_np(cu_np, cu_ps_e, 192, window=64, rel_ext=64)
        h_a3_eager = m_a11.hidden(ids_t, cu_ps_e, mx_np)
        (h_a3_eager * g11).sum().backward()

        eng.capture(ids_t, sample_cu=torch.from_numpy(cu_np), warmup_iters=1, _dryrun_cpu_capture=True)
        opt_gr.zero_grads()
        for k in IAF.CACHE_STATS:
            IAF.CACHE_STATS[k] = 0
        cu_ps_cap = torch.from_numpy(cu_np)
        A11.attach_preseed_from_cu_np(cu_np, cu_ps_cap, 192, window=64, rel_ext=64)
        h_cap = eng.run_hidden(ids_t, cu_ps_cap)
        (h_cap * g11).sum().backward()
        # Verify `_block_bounds` hits preseeded cache with 0 misses on the active `(ds_view, de_view)` owner!
        ds_act, de_act = IAF._BOUNDS_OWNER[0], IAF._BOUNDS_OWNER[1]
        _ = IAF._block_bounds(ds_act, de_act, 192, True, 64, 64, 64)
        _ = IAF._block_bounds(ds_act, de_act, 192, True, 64, 32, 64)
        _ = IAF._block_bounds(ds_act, de_act, 192, False, 64, 32, 64)
        assert (
            IAF.CACHE_STATS["bounds_misses"] == 0
            and IAF.CACHE_STATS["far_misses"] == 0
            and IAF.CACHE_STATS["bounds_hits"] == 3
            and IAF.CACHE_STATS["far_hits"] >= 1
        ), f"Expected 0 misses and >0 hits under A11 preseed, got {IAF.CACHE_STATS}"
        f_exact = (h_cap.float() - h_a3_eager.float()).abs().max().item()
        b_exact = max(
            (p1.grad.float() - p2.grad.float()).abs().max().item()
            for (n1, p1), (n2, p2) in zip(m_a11.named_parameters(), m_gr.named_parameters())
            if p1.grad is not None and p2.grad is not None and id(p2) in eng._param_grad_map
        )
        assert f_exact == 0.0 and b_exact == 0.0, f"A3xA11 capture replay not bit-exact: fwd={f_exact:.2e} bwd={b_exact:.2e}"
        print(
            f"[PASS] A3 v2 x A11 GraphedTrunkEngine Super-Segments + capture/run_hidden "
            f"(vs_ref fwd={f_diff:.2e} bwd_trunk={b_trunk_diff:.2e}; vs_eager_a3v2 fwd={f_exact:.1f} bwd={b_exact:.1f})",
            flush=True,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
