"""Unit tests (`Rule 12(a), (d), (e)`) for `sr63_cuda_graphs.py` (`fp32` fwd+bwd, `inference_mode`, ckpt/resume).

Run standalone:
    python3 test_sr63_cuda_graphs.py
"""
from __future__ import annotations

import copy
import os
import sys

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import inkling_attn_fused as IAF
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr63_cuda_graphs as CG


def _make_test_cfg(
    layers: int = 12,
    hidden: int = 128,
    inter: int = 192,
    heads: int = 4,
    kv_heads: int = 2,
    head_dim: int = 64,
    act_ckpt: bool = False,
    seq_len: int = 256,
) -> dict:
    loop_start = min(3, max(0, layers - 1))
    return dict(
        M.CONFIG,
        vocab=512,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=layers,
        hidden=hidden,
        inter=inter,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        qk_l2_clip_threshold=16.0 if head_dim == 64 else 22.627416997969522,
        seq_len=seq_len,
        sliding_window_size=64,
        d_rel=16,
        rel_extent=64,
        sconv_kernel_size=4,
        loop_start=loop_start,
        loop_end=layers,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=bool(act_ckpt),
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


def _attach_test_surface_rows(model: M.Inkling2Mini, device: torch.device) -> None:
    V = int(model.c["vocab"])
    g = torch.Generator(device="cpu").manual_seed(99)
    idx = torch.arange(V, dtype=torch.long)
    surf = idx.unsqueeze(1).repeat(1, 3)
    dup_idx = torch.arange(32, min(96, V), dtype=torch.long)
    surf[dup_idx, 0] = torch.randint(4, 32, (dup_idx.numel(),), generator=g, dtype=torch.long)
    surf[dup_idx, 1] = torch.randint(4, 32, (dup_idx.numel(),), generator=g, dtype=torch.long)
    surf[dup_idx, 2] = torch.randint(4, 32, (dup_idx.numel(),), generator=g, dtype=torch.long)
    surf_dev = surf.to(device=device)
    model.surface_rows = surf_dev
    LEX.zero_non_owner_(model.embed.weight.data, surf_dev)
    model.head_surface_rows = surf_dev
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_dev)


def _sample_varlen_batch(B_micro: int, T: int, vocab: int, eos_id: int, seed: int, device: torch.device):
    g = torch.Generator(device="cpu").manual_seed(seed)
    ids_2d = torch.randint(4, vocab, (B_micro, T), generator=g, dtype=torch.long)
    # Plant variable numbers of document boundaries (`eos_id`) to exercise `cu_pad` shrinking & growing
    n_eos = (seed % 5) + 1
    for j in range(n_eos):
        r = j % B_micro
        c = ((seed * 37 + j * 53) % max(1, T - 4)) + 2
        ids_2d[r, c] = eos_id
    ids_2d_dev = ids_2d.to(device=device)
    cu, mx = M.doc_boundaries(ids_2d_dev, eos_id=eos_id)
    return ids_2d_dev.reshape(-1), cu, mx


def test_static_trunk_meta_bit_exact(device: torch.device = torch.device("cpu")) -> None:
    N = 320  # Intentionally non-multiple of 64 to test tile-tail padding as well as aligned blocks
    for N_cur in (256, N):
        meta_eng = CG.StaticTrunkMeta(
            M, N=N_cur, n_floor=64, alpha=0.5, window=64, rel_ext=64, device=device
        )
        # Sequence of variable document counts (`8 -> 2 -> 11 -> 1`) to test `cu_pad` right-fill & shrink
        cu_list = [
            torch.tensor([0, 31, 70, 128, 129, 190, 240, N_cur], dtype=torch.int32, device=device),
            torch.tensor([0, N_cur], dtype=torch.int32, device=device),
            torch.tensor([0, 5, 19, 64, 65, 127, 128, 180, 210, 250, N_cur], dtype=torch.int32, device=device),
            torch.tensor([0, 111, N_cur], dtype=torch.int32, device=device),
        ]
        ref_fn = getattr(M, "_build_doc_meta_ref", M.build_doc_meta)
        for cu in cu_list:
            out = meta_eng.refresh(cu)
            ref_ds, ref_de, ref_ls, ref_s1, ref_s2, ref_s3 = ref_fn(cu, N_cur, 64, 0.5)
            assert torch.equal(out[0], ref_ds), "doc_start mismatch"
            assert torch.equal(out[1], ref_de), "doc_end mismatch"
            assert torch.allclose(out[2], ref_ls, atol=0.0, rtol=0.0), "log_scale mismatch vs ref"
            assert torch.equal(out[3], ref_s1), "same1 mismatch"
            assert torch.equal(out[4], ref_s2), "same2 mismatch"
            assert torch.equal(out[5], ref_s3), "same3 mismatch"
            if ref_fn is not M.build_doc_meta:
                fds, fde, fls, fs1, fs2, fs3 = M.build_doc_meta(cu, N_cur, 64, 0.5)
                assert torch.equal(out[0], fds) and torch.equal(out[1], fde)
                assert torch.allclose(out[2], fls, atol=2e-7, rtol=0.0), "log_scale >1-ULP mismatch vs fast"
                assert torch.equal(out[3], fs1) and torch.equal(out[4], fs2) and torch.equal(out[5], fs3)
            for (n_key, is_sl, w, bm, bn), (kv_lo, q_hi) in meta_eng.bounds_buffers.items():
                IAF._BOUNDS_CACHE.clear()
                IAF._BOUNDS_OWNER = (None, None, -1, -1)
                ref_kv_lo, ref_q_hi = IAF._block_bounds(ref_ds, ref_de, n_key, is_sl, w, bm, bn)
                assert torch.equal(kv_lo, ref_kv_lo), f"kv_lo mismatch for {(is_sl, w, bm, bn)}"
                assert torch.equal(q_hi, ref_q_hi), f"q_hi mismatch for {(is_sl, w, bm, bn)}"


def test_fp32_super_segments_fwd_bwd_and_ckpt_resume() -> None:
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    device = torch.device("cpu")

    # Test all Super-Segment topologies (`K = 0, 1, 2, 3, 4`), `hd=64 & 128`, `act_ckpt = False & True`, `n_micro = 1 & 2`
    cases = [
        dict(layers=2, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, n_micro=1),
        dict(layers=6, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, n_micro=2),
        dict(layers=12, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, n_micro=2),
        dict(layers=18, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=128, act_ckpt=True, n_micro=2),
        dict(layers=24, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, n_micro=1),
    ]
    for idx_case, spec in enumerate(cases):
        n_micro = spec.pop("n_micro")
        cfg = _make_test_cfg(**spec, seq_len=128)
        N_micro = 2 * 128

        m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
        m_ref.init_weights(seed=idx_case)
        _attach_test_surface_rows(m_ref, device)

        m_seg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
        m_seg.load_state_dict(copy.deepcopy(m_ref.state_dict()))
        m_seg.surface_rows = m_ref.surface_rows.clone()
        m_seg.head_surface_rows = m_ref.head_surface_rows.clone()

        opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
        opt_seg = OZ.ShardedInklingMuonH(m_seg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
        eng = CG.GraphedTrunkEngine(M, m_seg, opt_seg, N_micro=N_micro, eos_id=cfg["eos_id"])

        opt_ref.zero_grads()
        opt_seg.zero_grads()

        for m_i in range(n_micro):
            ids_1d, cu, mx = _sample_varlen_batch(
                2, 128, cfg["vocab"], cfg["eos_id"], seed=100 * idx_case + m_i, device=device
            )
            g_out = torch.Generator(device="cpu").manual_seed(500 + 10 * idx_case + m_i)
            upstream = torch.randn((N_micro, cfg["hidden"]), generator=g_out, dtype=torch.float32, device=device)

            h_ref = m_ref.hidden(ids_1d, cu, mx)
            h_seg = eng.run_eager_segments(ids_1d, cu)

            max_fwd_diff = float((h_ref - h_seg).abs().max().item())
            assert max_fwd_diff <= 1e-6, f"case {idx_case} micro {m_i} fwd diff {max_fwd_diff}"

            loss_ref = (h_ref * upstream).sum()
            loss_ref.backward()

            loss_seg = (h_seg * upstream).sum()
            in_grads = torch.autograd.grad(
                loss_seg,
                tuple(p for p in m_seg.parameters() if p.requires_grad),
                only_inputs=True,
                allow_unused=True,
            )
            for p, g in zip((p for p in m_seg.parameters() if p.requires_grad), in_grads):
                if g is not None and id(p) in eng._param_grad_map:
                    eng._param_grad_map[id(p)].add_(g.float())

        # Compare every parameter gradient in FP32
        for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_seg.named_parameters()):
            assert n1 == n2
            if p1.grad is None and p2.grad is None:
                continue
            if id(p2) not in eng._param_grad_map:
                continue
            assert p1.grad is not None and p2.grad is not None, f"missing grad on {n1}"
            g_diff = float((p1.grad.float() - p2.grad.float()).abs().max().item())
            assert g_diff <= 1e-5, f"case {idx_case} param {n1} grad diff {g_diff}"

        # Step both optimizers (`lr > 0`) and verify weights, folded checkpoint keys, and rank_state_dict resume!
        g_h = torch.Generator(device="cpu").manual_seed(900 + idx_case)
        fake_gh = torch.randn_like(opt_ref.g_head_sh, generator=g_h)
        opt_ref.g_head_sh.copy_(fake_gh)
        opt_seg.g_head_sh.copy_(fake_gh)
        opt_ref.step(0.01, 0.004, fake_gh, [], mom_cd_frac=0.0, batch_mult=1.0, fball_radius_scale=1.0)
        opt_seg.step(0.01, 0.004, fake_gh, [], mom_cd_frac=0.0, batch_mult=1.0, fball_radius_scale=1.0)

        sd_ref = opt_ref.export_folded_eval_state_dict()
        sd_seg = opt_seg.export_folded_eval_state_dict()
        assert list(sd_ref.keys()) == list(sd_seg.keys()), "folded checkpoint keys changed"
        for k in sd_ref:
            w_diff = float((sd_ref[k].float() - sd_seg[k].float()).abs().max().item())
            assert w_diff <= 1e-5, f"case {idx_case} folded weight {k} diff {w_diff}"

        rsd_ref = opt_ref.rank_state_dict()
        rsd_seg = opt_seg.rank_state_dict()
        assert list(rsd_ref.keys()) == list(rsd_seg.keys()), "optimizer rank_state_dict keys changed"

        # Test `load_rank_state_dict` resume invariance AND `torch.inference_mode()` safety
        m_resumed = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
        m_resumed.load_state_dict(copy.deepcopy(m_seg.state_dict()))
        m_resumed.surface_rows = m_ref.surface_rows.clone()
        m_resumed.head_surface_rows = m_ref.head_surface_rows.clone()
        opt_resumed = OZ.ShardedInklingMuonH(m_resumed, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
        rsd_copy = copy.deepcopy(rsd_seg)
        opt_resumed.load_rank_state_dict(rsd_copy, rsd_copy)
        for k, v in m_seg.state_dict().items():
            assert torch.allclose(m_resumed.state_dict()[k].float(), v.float(), atol=1e-6), f"resume mismatch {k}"

        m_seg._cuda_graph_engine = eng
        eng.ready = True  # Even if marked ready, `inference_mode` / `eval` / `N != captured_N` must bypass cleanly!
        ids_eval = torch.randint(4, cfg["vocab"], (2, 128), dtype=torch.long, device=device)
        with torch.inference_mode():
            # Test even while `m_seg.training == True` AND `N == N_micro` so `inference_mode` guard is exercised directly
            cu_ev, mx_ev = M.doc_boundaries(ids_eval, eos_id=cfg["eos_id"])
            h_seg_tr = m_seg.hidden(ids_eval.reshape(-1), cu_ev, mx_ev)
            h_ref_tr = m_ref.hidden(ids_eval.reshape(-1), cu_ev, mx_ev)
            m_seg.eval()
            m_ref.eval()
            sub_seg = M._M(m_seg, None, device, cfg["seq_len"])
            sub_ref = M._M(m_ref, None, device, cfg["seq_len"])
            logits_seg = sub_seg.logits(ids_eval)
            logits_ref = sub_ref.logits(ids_eval)
            eval_diff = float((logits_seg.float() - logits_ref.float()).abs().max().item())
            tr_diff = float((h_seg_tr.float() - h_ref_tr.float()).abs().max().item())
            assert eval_diff <= 1e-5 and tr_diff <= 1e-5, f"inference_mode eval diff {eval_diff} / {tr_diff}"
        CG.uninstall_graphed_trunk(m_seg, opt_seg)


def test_compiled_donated_buffers_cpu() -> None:
    """Verify full `install_graphed_trunk(_dryrun_cpu_capture=True)` + `m.hidden` + 2-micro backward (`K=0,1,2,3`, `act_ckpt=0/1`, AOT `donated_buffer`)."""
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    device = torch.device("cpu")
    saved_fns = (
        M._MLP_POST_NORMED,
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MSG_GATE,
    )
    try:
        M.compile_blocks(backend="aot_eager")
        for layers, hd, act_ckpt in (
            (4, 64, False),   # K = 0
            (6, 64, False),   # K = 1
            (12, 64, False),  # K = 2 (multiple normed_blocks across segments!)
            (18, 128, True),  # K = 3 + split act_ckpt
            (24, 128, True),  # K = 4 (1.2B-equivalent 24L geometry) + zero-copy segment outputs
        ):
            cfg = _make_test_cfg(
                layers=layers,
                hidden=64,
                inter=96,
                heads=4,
                kv_heads=2,
                head_dim=hd,
                act_ckpt=act_ckpt,
                seq_len=128,
            )
            N_micro = 2 * 128
            m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_ref.init_weights(seed=11 + layers)
            _attach_test_surface_rows(m_ref, device)

            m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_cg.load_state_dict({k: v.clone() for k, v in m_ref.state_dict().items()})
            m_cg.surface_rows = m_ref.surface_rows.clone()
            m_cg.head_surface_rows = m_ref.head_surface_rows.clone()

            opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
            opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

            sample_ids, sample_cu, sample_mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=3, device=device)
            # Trigger AOTAutograd backward compile with `saved_tensors_use_once=True` (`donated_buffer=True`)
            m_cg.hidden(sample_ids, sample_cu, sample_mx).sum().backward()
            opt_cg.zero_grads()

            eng = CG.install_graphed_trunk(
                M,
                m_cg,
                opt_cg,
                N_micro=N_micro,
                eos_id=cfg["eos_id"],
                sample_ids_1d=sample_ids,
                sample_cu=sample_cu,
                _dryrun_cpu_capture=True,
            )
            assert getattr(M, "USE_CUDA_GRAPHS", False) is True
            # Verify zero-copy inter-segment static buffer sharing (`seg[j+1].static_inputs[1:]` views `seg[0..j].static_outputs`)
            for j in range(len(eng.segments) - 1):
                nxt_in = eng.segments[j + 1].static_inputs
                assert nxt_in[1].data_ptr() == eng.segments[j].static_outputs[5].data_ptr()
                assert nxt_in[2].data_ptr() == eng.segments[j].static_outputs[6].data_ptr()
                exp_nbs_ptrs = [t.data_ptr() for s in eng.segments[: j + 1] for t in s.static_outputs[7:]]
                assert [t.data_ptr() for t in nxt_in[3:]] == exp_nbs_ptrs

            opt_ref.zero_grads()
            opt_cg.zero_grads()
            max_h_diff = 0.0
            for m_i in range(2):
                ids_1d, cu, mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=30 + m_i, device=device)
                up = torch.randn((N_micro, cfg["hidden"]), device=device, dtype=torch.float32) * 0.05
                h_ref = m_ref.hidden(ids_1d, cu, mx)
                h_cg = m_cg.hidden(ids_1d, cu, mx)
                assert not m_cg._cuda_graph_engine.in_flight or h_cg.requires_grad
                max_h_diff = max(max_h_diff, float((h_ref - h_cg).abs().max().item()))
                (h_ref * up).sum().backward()
                (h_cg * up).sum().backward()
                assert not m_cg._cuda_graph_engine.in_flight

            max_g_diff = 0.0
            for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
                if p1.grad is not None and p2.grad is not None:
                    max_g_diff = max(max_g_diff, float((p1.grad - p2.grad).abs().max().item()))
            assert max_h_diff <= 1e-5, f"CPU full capture {layers}L hidden diff {max_h_diff}"
            assert max_g_diff <= 5e-5, f"CPU full capture {layers}L grad diff {max_g_diff}"
            CG.uninstall_graphed_trunk(m_cg, opt_cg)
            assert getattr(M, "USE_CUDA_GRAPHS", True) is False
    finally:
        (
            M._MLP_POST_NORMED,
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MSG_GATE,
        ) = saved_fns
        try:
            import inkling_attn_fused as _iaf_clean
            _iaf_clean._GL_STATE.clear()
            _iaf_clean._BOUNDS_CACHE.clear()
            _iaf_clean._BOUNDS_OWNER = (None, None, -1, -1)
        except Exception:
            pass
        torch._dynamo.reset()


def verify_gpu_quick(device: torch.device) -> dict:
    """Fast `< 1.5s` on-device SM90 `CUDAGraph` capture + replay + `act_ckpt=1` + `inference_mode` verification."""
    assert device.type == "cuda"
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)

    test_static_trunk_meta_bit_exact(device=device)

    results = {}
    try:
        import inkling_attn_fused as _iaf_pre
        saved_gl = dict(getattr(_iaf_pre, "_GL_STATE", {}))
    except Exception:
        saved_gl = {}
    saved_fns = (
        M._MLP_POST_NORMED,
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MSG_GATE,
    )
    try:
        for label, layers, hd, ckpt, use_aot in (
            ("6l_hd64", 6, 64, False, False),
            ("6l_hd128_ckpt", 6, 128, True, False),
            ("6l_hd64_aot_donated", 6, 64, False, True),
        ):
            if use_aot:
                M.compile_blocks(backend="aot_eager")
            else:
                (
                    M._MLP_POST_NORMED,
                    M._SLIDE_PRE,
                    M._FULL_PRE,
                    M._ATTN_POST,
                    M._MLP_POST,
                    M._MSG_GATE,
                ) = saved_fns
            cfg = _make_test_cfg(layers=layers, hidden=128, inter=256, heads=4, kv_heads=2, head_dim=hd, act_ckpt=ckpt, seq_len=256)
            N_micro = 2 * 256
            m_ref = M.Inkling2Mini(cfg).to(device=device)
            m_ref.init_weights(seed=7)
            _attach_test_surface_rows(m_ref, device)

            m_cg = M.Inkling2Mini(cfg).to(device=device)
            m_cg.load_state_dict({k: v.clone() for k, v in m_ref.state_dict().items()})
            m_cg.surface_rows = m_ref.surface_rows.clone()
            m_cg.head_surface_rows = m_ref.head_surface_rows.clone()

            opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
            opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

            sample_ids, sample_cu, sample_mx = _sample_varlen_batch(2, 256, cfg["vocab"], cfg["eos_id"], seed=1, device=device)
            if use_aot:
                # Warmup backward before CUDAGraph capture so AOTAutograd compiles with `donated_buffer=True`
                m_cg.hidden(sample_ids, sample_cu, sample_mx).float().sum().backward()
                opt_cg.zero_grads()
            CG.install_graphed_trunk(M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"], sample_ids_1d=sample_ids, sample_cu=sample_cu)

            opt_ref.zero_grads()
            opt_cg.zero_grads()
            max_h_diff = 0.0
            for m_i in range(2):
                ids_1d, cu, mx = _sample_varlen_batch(2, 256, cfg["vocab"], cfg["eos_id"], seed=20 + m_i, device=device)
                up = torch.randn((N_micro, cfg["hidden"]), device=device, dtype=torch.bfloat16) * 0.05
                h_ref = m_ref.hidden(ids_1d, cu, mx)
                h_cg = m_cg.hidden(ids_1d, cu, mx)
                max_h_diff = max(max_h_diff, float((h_ref.float() - h_cg.float()).abs().max().item()))
                (h_ref.float() * up.float()).sum().backward()
                (h_cg.float() * up.float()).sum().backward()

            max_g_diff = 0.0
            for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
                if p1.grad is not None and p2.grad is not None:
                    denom = max(1.0, float(p1.grad.float().abs().max().item()))
                    max_g_diff = max(max_g_diff, float((p1.grad.float() - p2.grad.float()).abs().max().item()) / denom)

            assert max_h_diff <= 5e-3, f"GPU CUDAGraph {label} hidden diff {max_h_diff}"
            assert max_g_diff <= 1e-2, f"GPU CUDAGraph {label} rel grad diff {max_g_diff}"

            ids_eval = torch.randint(4, cfg["vocab"], (2, 256), dtype=torch.long, device=device)
            with torch.inference_mode():
                # Test at exact `N_micro` (`2 * 256 = 512`) while `m_cg.training == True` AND via `_M.logits`
                cu_ev, mx_ev = M.doc_boundaries(ids_eval, eos_id=cfg["eos_id"])
                h_tr_cg = m_cg.hidden(ids_eval.reshape(-1), cu_ev, mx_ev)
                h_tr_ref = m_ref.hidden(ids_eval.reshape(-1), cu_ev, mx_ev)
                m_cg.eval()
                m_ref.eval()
                out_a = M._M(m_cg, None, device, cfg["seq_len"]).logits(ids_eval)
                out_b = M._M(m_ref, None, device, cfg["seq_len"]).logits(ids_eval)
                infer_diff = max(
                    float((out_a.float() - out_b.float()).abs().max().item()),
                    float((h_tr_cg.float() - h_tr_ref.float()).abs().max().item()),
                )
            assert infer_diff == 0.0, f"GPU inference_mode diff {infer_diff}"

            CG.uninstall_graphed_trunk(m_cg, opt_cg)
            results[label] = {"max_h_diff": max_h_diff, "max_rel_g_diff": max_g_diff, "infer_diff": infer_diff}
    finally:
        (
            M._MLP_POST_NORMED,
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MSG_GATE,
        ) = saved_fns
        try:
            import inkling_attn_fused as _iaf_clean
            _iaf_clean._GL_STATE.clear()
            _iaf_clean._GL_STATE.update(saved_gl)
            _iaf_clean._BOUNDS_CACHE.clear()
            _iaf_clean._BOUNDS_OWNER = (None, None, -1, -1)
        except Exception:
            pass
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    return results


def test_post_accumulate_hooks_and_a10_dispatch_cpu() -> None:
    """Verify Area A8/A9 `register_post_accumulate_grad_hook` (including `p.grad = None` release) & Area A10 `dispatch_block`."""
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    device = torch.device("cpu")

    cfg = _make_test_cfg(layers=12, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=True, seq_len=128)
    N_micro = 2 * 128
    m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_ref.init_weights(seed=77)
    _attach_test_surface_rows(m_ref, device)

    m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_cg.load_state_dict({k: v.clone() for k, v in m_ref.state_dict().items()})
    m_cg.surface_rows = m_ref.surface_rows.clone()
    m_cg.head_surface_rows = m_ref.head_surface_rows.clone()

    opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
    opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

    # Install mock Area A10 per-layer selective checkpoint plan (`layers 0..7 = split`, `layers 8..11 = direct`)
    for li, blk in enumerate(m_ref.layers):
        blk.layer_idx = li
    for li, blk in enumerate(m_cg.layers):
        blk.layer_idx = li

    def _mock_plan(_M, _blk, _h, _msg):
        return tuple("fused_split" if i < 8 else "direct" for i in range(12))

    def _mock_dispatch(M_mod, blk, h, nbs, msg, meta):
        plan = _mock_plan(M_mod, blk, h, msg)
        if plan[blk.layer_idx] == "direct":
            inkling_ckpt.STATS["direct_visits"] = inkling_ckpt.STATS.get("direct_visits", 0) + 1
            return blk(h, nbs, msg, meta)
        return inkling_ckpt.split_block(M_mod, blk, h, nbs, msg, meta)

    orig_grad_ckpt = M.grad_ckpt
    inkling_ckpt._resolve_plan = _mock_plan
    inkling_ckpt.dispatch_block = _mock_dispatch
    inkling_ckpt.STATS["direct_visits"] = 0
    M.grad_ckpt = lambda fn, *a, **kw: _mock_dispatch(M, fn, *a) if isinstance(fn, M.Block) and not kw else orig_grad_ckpt(fn, *a, **kw)

    handles = []
    try:
        s_ids, s_cu, _ = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=301, device=device)
        CG.install_graphed_trunk(
            M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
            sample_ids_1d=s_ids, sample_cu=s_cu, warmup_iters=1, _dryrun_cpu_capture=True,
        )

        # Register A8/A9-style hooks on all requires_grad parameters (firing on final microbatch and setting `p.grad = None`)
        armed = [False]
        hit_counts: dict[str, int] = {}
        captured_grads: dict[str, torch.Tensor] = {}
        fire_order: list[str] = []
        for name, p in m_cg.named_parameters():
            if p.requires_grad and not name.startswith("lm_head."):
                hit_counts[name] = 0

                def _mk_hook(nm: str):
                    def _hk(param: torch.Tensor):
                        hit_counts[nm] += 1
                        if armed[0]:
                            fire_order.append(nm)
                            assert param.grad is not None, f"param.grad was None when hook fired for {nm}"
                            captured_grads[nm] = param.grad.detach().clone()
                            param.grad = None  # Simulate Area A8 immediate HBM release

                    return _hk

                handles.append(p.register_post_accumulate_grad_hook(_mk_hook(name)))

        for step_idx in range(2):
            opt_ref.zero_grads()
            opt_cg.zero_grads()
            for k in hit_counts:
                hit_counts[k] = 0
            captured_grads.clear()
            fire_order.clear()

            for m_i in range(2):
                armed[0] = (m_i == 1)
                ids_1d, cu, mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=400 + 10 * step_idx + m_i, device=device)
                g_up = torch.Generator(device="cpu").manual_seed(500 + 10 * step_idx + m_i)
                up = torch.randn((N_micro, cfg["hidden"]), generator=g_up, dtype=torch.float32) * 0.05

                h_ref = m_ref.hidden(ids_1d, cu, mx)
                h_cg = m_cg.hidden(ids_1d, cu, mx)
                assert float((h_ref - h_cg).abs().max().item()) <= 1e-5

                (h_ref * up).sum().backward()
                (h_cg * up).sum().backward()

            for nm, cnt in hit_counts.items():
                assert cnt == 2, f"Expected 2 hook fires across 2 microbatches for {nm}, got {cnt}"
            # Verify top layer (`layers.11`) fired strictly before bottom layer (`layers.0`) and `embed`
            idx_l11 = next(i for i, nm in enumerate(fire_order) if nm.startswith("layers.11."))
            idx_l0 = next(i for i, nm in enumerate(fire_order) if nm.startswith("layers.0."))
            idx_emb = next(i for i, nm in enumerate(fire_order) if nm.startswith("embed."))
            assert idx_l11 < idx_l0 < idx_emb, f"Unexpected reverse-layer hook order: l11={idx_l11}, l0={idx_l0}, emb={idx_emb}"

            for nm, p_ref in m_ref.named_parameters():
                if p_ref.requires_grad and p_ref.grad is not None:
                    g_cap = captured_grads[nm]
                    denom = max(1.0, float(p_ref.grad.abs().max().item()))
                    assert float((p_ref.grad - g_cap).abs().max().item()) / denom <= 5e-5, f"Hook grad mismatch on {nm} at step {step_idx}"

        assert inkling_ckpt.STATS.get("direct_visits", 0) > 0
        CG.uninstall_graphed_trunk(m_cg, opt_cg)
    finally:
        for h in handles:
            h.remove()
        M.grad_ckpt = orig_grad_ckpt
        for attr in ("_resolve_plan", "dispatch_block"):
            if hasattr(inkling_ckpt, attr):
                delattr(inkling_ckpt, attr)
        inkling_ckpt.STATS.pop("direct_visits", None)


def test_a5_a6_and_tuple_cu_compat_cpu() -> None:
    """Verify Area A5 (`_SR37` / `_G8_LIVE`), Area A6 (`_A6_MLP.refresh_model_mlp_cache`), and `(cu, mx)` tuple `sample_cu`."""
    device = torch.device("cpu")
    cfg = _make_test_cfg(layers=6, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, seq_len=128)
    N_micro = 2 * 128
    m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_cg.init_weights(seed=88)
    opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

    refresh_calls = [0]
    sr37_calls = [0]

    class _MockA6:
        @staticmethod
        def refresh_model_mlp_cache(mdl):
            assert mdl is m_cg
            refresh_calls[0] += 1

    class _MockSR37:
        @staticmethod
        def use_triton(_x, _flag):
            return True

        @staticmethod
        def embed_norm_and_smear(x_emb, embed_norm, smear_proj, smear_bias, same1, eps, act_dt):
            sr37_calls[0] += 1
            hs = M.rms_norm(x_emb, embed_norm, eps).to(act_dt)
            if smear_proj is not None:
                g_sm = 0.20 * torch.sigmoid(
                    torch.nn.functional.linear(hs, smear_proj.unsqueeze(0).to(act_dt)).float() + smear_bias.float()
                )
                prev_h = torch.nn.functional.pad(hs[:-1].float() * same1, (0, 0, 1, 0))
                hs = ((1.0 - g_sm) * hs.float() + g_sm * prev_h).to(act_dt)
            return hs

    had_a6 = hasattr(M, "_A6_MLP")
    old_a6 = getattr(M, "_A6_MLP", None)
    had_mode = hasattr(M, "A6_MODE")
    old_mode = getattr(M, "A6_MODE", 0)
    had_sr37 = hasattr(M, "_SR37")
    old_sr37 = getattr(M, "_SR37", None)
    had_g8 = hasattr(M, "_G8_LIVE")
    old_g8 = getattr(M, "_G8_LIVE", False)
    had_g8_acc = hasattr(M, "G8_ACCUM")
    old_g8_acc = getattr(M, "G8_ACCUM", False)

    M._A6_MLP = _MockA6
    M.A6_MODE = 3
    M._SR37 = _MockSR37
    M.G8_ACCUM = True
    M._G8_LIVE = False
    try:
        s_ids, s_cu, s_mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=601, device=device)
        # Pass `(s_cu, s_mx)` 2-tuple directly to verify belt-and-suspenders tuple unwrapping
        eng = CG.install_graphed_trunk(
            M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
            sample_ids_1d=s_ids, sample_cu=(s_cu, s_mx), warmup_iters=1, _dryrun_cpu_capture=True,
        )
        assert refresh_calls[0] == 1, f"Expected 1 A6 cache refresh during capture, got {refresh_calls[0]}"
        assert sr37_calls[0] >= 1, f"Expected _SR37.embed_norm_and_smear calls during capture, got {sr37_calls[0]}"
        _ = eng.meta_engine.refresh((s_cu, s_mx))

        opt_cg.zero_grads()
        h = eng.run_hidden(s_ids, s_cu, s_mx)
        assert refresh_calls[0] == 2, f"Expected A6 cache refresh on run_hidden, got {refresh_calls[0]}"
        h.sum().backward()
        CG.uninstall_graphed_trunk(m_cg, opt_cg)
    finally:
        if had_a6:
            M._A6_MLP = old_a6
        else:
            delattr(M, "_A6_MLP")
        if had_mode:
            M.A6_MODE = old_mode
        else:
            delattr(M, "A6_MODE")
        if had_sr37:
            M._SR37 = old_sr37
        else:
            delattr(M, "_SR37")
        if had_g8:
            M._G8_LIVE = old_g8
        else:
            delattr(M, "_G8_LIVE")
        if had_g8_acc:
            M.G8_ACCUM = old_g8_acc
        else:
            delattr(M, "G8_ACCUM")


def test_a9_zero1_adam_and_ag_engine_compat_cpu() -> None:
    """Verify Area A9 (`ZeRO1AdamController` + `_ag_engine` Head-Last overlap) + Area A3 (`_a3_far_inplace`) + Area A10 (`sac_full_attn_pre/post`)."""
    import types

    device = torch.device("cpu")
    cfg = _make_test_cfg(layers=6, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=True, seq_len=128)
    N_micro = 2 * 128
    m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_cg.init_weights(seed=91)
    opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

    # 1. Mock Area A9 `ZeRO1AdamController` (`opt.use_zero1_adam` + `opt.zero1_adam`) and `_ag_engine` (`wait_trunk` leaving `_pending_head` intact)
    emb_g = torch.zeros_like(opt_cg.emb, dtype=torch.float32)
    non2d_gs = [torch.zeros_like(p, dtype=torch.float32) for p in opt_cg.non_2d]
    trunk_waits = [0]

    class _MockZ1:
        emb_g_view = emb_g
        _non2d_grad_views = non2d_gs

        @staticmethod
        def zero_grads():
            emb_g.zero_()
            for g in non2d_gs:
                g.zero_()

    class _MockAG:
        def __init__(self):
            self._pending_b0 = True
            self._pending_head = True
            self.finish_all_calls = 0

        def wait_b2(self):
            pass

        def wait_b1(self):
            pass

        def wait_b0(self):
            trunk_waits[0] += 1
            self._pending_b0 = False

        def wait_b0_l0(self):
            pass

        def wait_b0_rest(self):
            pass

        def has_pending(self):
            return bool(self._pending_b0 or self._pending_head)

        def finish_all(self):
            self.finish_all_calls += 1
            self._pending_b0 = False
            self._pending_head = False

    opt_cg.use_zero1_adam = True
    opt_cg.zero1_adam = _MockZ1()
    ag = _MockAG()
    opt_cg._ag_engine = ag

    # 2. Mock Area A10 `sr43_sac_ckpt` (`sac_full_attn_pre` / `sac_full_attn_post`) via `inkling_ckpt._resolve_plan`
    for li, blk in enumerate(m_cg.layers):
        blk.layer_idx = li
    sac_hits = [0, 0]
    fake_sac = types.ModuleType("sr43_sac_ckpt")

    def _sac_pre(M_mod, blk, hidden_states, normed_blocks, msg_g, meta, mode="sac_full"):
        sac_hits[0] += 1
        return inkling_ckpt._pre(M_mod, blk, hidden_states, normed_blocks, msg_g, meta)

    def _sac_post(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, msg_g, meta, mode="sac_full"):
        sac_hits[1] += 1
        return inkling_ckpt._post(M_mod, blk, attn_out, q_in, hidden_states, normed_blocks, msg_g, meta)

    fake_sac.sac_full_attn_pre = _sac_pre
    fake_sac.sac_full_attn_post = _sac_post
    saved_sac = sys.modules.get("sr43_sac_ckpt")
    sys.modules["sr43_sac_ckpt"] = fake_sac
    had_rp = hasattr(inkling_ckpt, "_resolve_plan")
    old_rp = getattr(inkling_ckpt, "_resolve_plan", None)
    plan_list = ["sac_full" if not blk.is_sliding else "ckpt" for blk in m_cg.layers]
    inkling_ckpt._resolve_plan = lambda *_a, **_k: plan_list

    try:
        s_ids, s_cu, s_mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=701, device=device)
        eng = CG.install_graphed_trunk(
            M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
            sample_ids_1d=s_ids, sample_cu=s_cu, warmup_iters=1, _dryrun_cpu_capture=True,
        )
        assert opt_cg.emb.grad is not None and opt_cg.emb.grad.data_ptr() == emb_g.data_ptr()
        assert ag.finish_all_calls >= 1 and ag._pending_b0 is False and ag._pending_head is False
        assert sac_hits[0] >= 1 and sac_hits[1] >= 1

        # Verify Head-Last stays pending across trunk Super-Segments and finishes at `run_hidden` exit
        head_alive_mid_trunk = [False]
        orig_attn_call = M._attn_call

        def _spy_attn_call(*a, **kw):
            if ag._pending_head and not ag._pending_b0:
                head_alive_mid_trunk[0] = True
            return orig_attn_call(*a, **kw)

        M._attn_call = _spy_attn_call
        try:
            ag._pending_b0 = True
            ag._pending_head = True
            prev_fin = ag.finish_all_calls
            opt_cg.zero_grads()
            h = eng.run_hidden(s_ids, s_cu, s_mx)
            assert head_alive_mid_trunk[0] is True, "Expected Head-Last AG to remain overlapped during trunk segments"
            assert ag._pending_b0 is False and ag._pending_head is False and ag.finish_all_calls == prev_fin + 1
            h.sum().backward()
            assert float(emb_g.abs().max().item()) > 0.0
        finally:
            M._attn_call = orig_attn_call
        CG.uninstall_graphed_trunk(m_cg, opt_cg)
        assert not getattr(opt_cg, "_sr63_patched_zero_grads", False)
    finally:
        if saved_sac is None:
            sys.modules.pop("sr43_sac_ckpt", None)
        else:
            sys.modules["sr43_sac_ckpt"] = saved_sac
        if had_rp:
            inkling_ckpt._resolve_plan = old_rp
        elif hasattr(inkling_ckpt, "_resolve_plan"):
            delattr(inkling_ckpt, "_resolve_plan")


def test_phase2_a3_a5_a10_a11v6_compat_cpu() -> None:
    """Verify Area A3 (`FAR_INPLACE` `meta[8]` with vs without `_a11_preseed`), Area A5 (`install_a10_g8_bridge`),
    Area A10 (`sac_full_attn_pre/post` + `M.USE_CUDA_GRAPHS`), and Area A11v6 6-tile 9-slice `flat_bounds`."""
    import types as _types
    import inkling_attn_fused as _iaf

    device = torch.device("cpu")
    meta_eng = CG.StaticTrunkMeta(
        M, N=256, n_floor=64, alpha=1.0, window=64, rel_ext=64, device=device
    )
    cu = torch.tensor([0, 96, 256], dtype=torch.int32)
    mx = 160

    had_fi = hasattr(_iaf.InklingAttnFused, "FAR_INPLACE")
    old_fi = getattr(_iaf.InklingAttnFused, "FAR_INPLACE", False)
    old_pipe = CG._A11_PIPE
    _iaf.InklingAttnFused.FAR_INPLACE = True
    far_idx_calls = [0]

    class _MockPipe:
        ENABLED = True

        @staticmethod
        def build_doc_meta_fast(cu_s, N, n_floor, alpha, ref_fn, out_bufs=None):
            ds, de, ls, s1, s2, s3 = ref_fn(cu_s, N, n_floor, alpha)
            if out_bufs is not None:
                for dst, src in zip(out_bufs, (ds, de, ls, s1, s2, s3)):
                    dst.copy_(src)
                return out_bufs
            return ds, de, ls, s1, s2, s3

        @staticmethod
        def build_far_index_from_meta(*_a, **_kw):
            far_idx_calls[0] += 1
            return (torch.zeros(1, dtype=torch.long), torch.zeros(1, dtype=torch.long))

    CG._A11_PIPE = _MockPipe
    try:
        m_no_pre = meta_eng.refresh(cu, max_seqlen=mx)
        assert m_no_pre[8] == int(mx), f"Expected meta[8] == {mx} under FAR_INPLACE without preseed, got {m_no_pre[8]}"

        cu_pre = cu.clone()
        fake_flat = torch.arange(1, 71, dtype=torch.int32)
        cu_pre._a11_preseed = {
            "N": 256,
            "window": 64,
            "rel_ext": 64,
            "flat_bounds": fake_flat,
            "bounds": {},
            "cu_u": cu_pre,
            "cu_f": cu_pre.float(),
            "tot": 256,
            "far_mx": int(mx),
            "mx": int(mx),
        }
        _iaf._BOUNDS_CACHE.clear()
        m_with_pre = meta_eng.refresh(cu_pre, max_seqlen=mx)
        assert m_with_pre[8] is None, f"Expected meta[8] is None under FAR_INPLACE with preseed, got {m_with_pre[8]}"
        assert far_idx_calls[0] == 0 and ("far", 64) not in _iaf._BOUNDS_CACHE
        kv64_128, qh128 = _iaf._BOUNDS_CACHE[(256, True, 64, 64, 128)]
        assert int(kv64_128[0].item()) == 65 and int(qh128[0].item()) == 69
    finally:
        CG._A11_PIPE = old_pipe
        if had_fi:
            _iaf.InklingAttnFused.FAR_INPLACE = old_fi
        else:
            delattr(_iaf.InklingAttnFused, "FAR_INPLACE")
        _iaf._BOUNDS_CACHE.clear()

    # Verify `inkling_ckpt.install_a10_g8_bridge` + `M.USE_CUDA_GRAPHS` lifecycle
    cfg = _make_test_cfg(layers=8, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=True, seq_len=128)
    N_micro = 2 * 128
    m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_ref.init_weights(seed=91)
    m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_cg.init_weights(seed=91)
    for li, blk in enumerate(m_ref.layers):
        blk.layer_idx = li
    for li, blk in enumerate(m_cg.layers):
        blk.layer_idx = li
    opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
    opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

    sac_calls = {"pre": 0, "post": 0, "bridge": 0}
    mock_sac = _types.ModuleType("sr43_sac_ckpt")

    def _sac_pre(M_mod, blk, h, nbs, msg, meta, mode="sac_mm"):
        sac_calls["pre"] += 1
        return inkling_ckpt._pre(M_mod, blk, h, nbs, msg, meta)

    def _sac_post(M_mod, blk, attn_out, q_in, h, nbs, msg, meta, mode="sac_mm"):
        sac_calls["post"] += 1
        return inkling_ckpt._post(M_mod, blk, attn_out, q_in, h, nbs, msg, meta)

    mock_sac.sac_full_attn_pre = _sac_pre
    mock_sac.sac_full_attn_post = _sac_post
    orig_grad_ckpt = M.grad_ckpt
    old_sac_mod = sys.modules.get("sr43_sac_ckpt")
    sys.modules["sr43_sac_ckpt"] = mock_sac
    def _sac_dispatch(M_mod, blk, h, nbs, msg, meta):
        q, k, v, rel, sk, q_in = inkling_ckpt._pre(M_mod, blk, h, nbs, msg, meta)
        ao = inkling_ckpt._attn(M_mod, blk, q, k, v, rel, sk, meta)
        return inkling_ckpt._post(M_mod, blk, ao, q_in, h, nbs, msg, meta)

    inkling_ckpt._resolve_plan = lambda *_a: tuple("sac_mm" for _ in range(8))
    inkling_ckpt.dispatch_block = _sac_dispatch
    inkling_ckpt.install_a10_g8_bridge = lambda: sac_calls.__setitem__("bridge", sac_calls["bridge"] + 1)
    M.grad_ckpt = lambda fn, *a, **kw: _sac_dispatch(M, fn, *a) if isinstance(fn, M.Block) and not kw else orig_grad_ckpt(fn, *a, **kw)
    try:
        s_ids, s_cu, _ = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=902, device=device)
        eng = CG.install_graphed_trunk(
            M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
            sample_ids_1d=s_ids, sample_cu=s_cu, warmup_iters=1, _dryrun_cpu_capture=True,
        )
        assert getattr(M, "USE_CUDA_GRAPHS", False) is True
        assert sac_calls["pre"] > 0 and sac_calls["post"] > 0 and sac_calls["bridge"] > 0
        ids_1, cu_1, mx_1 = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=903, device=device)
        g_out = torch.randn(N_micro, cfg["hidden"], dtype=torch.float32, device=device)
        opt_ref.zero_grads()
        opt_cg.zero_grads()
        h_ref = m_ref.hidden(ids_1, cu_1, mx_1)
        h_cg = eng.run_hidden(ids_1, cu_1, mx_1)
        assert torch.allclose(h_ref, h_cg, atol=1e-6, rtol=1e-6)
        (h_ref * g_out).sum().backward()
        (h_cg * g_out).sum().backward()
        for p_r, p_c in zip(m_ref.parameters(), m_cg.parameters()):
            if p_r.grad is not None:
                assert torch.allclose(p_r.grad, p_c.grad, atol=1e-5, rtol=1e-5)
        CG.uninstall_graphed_trunk(m_cg, opt_cg)
        assert getattr(M, "USE_CUDA_GRAPHS", True) is False
    finally:
        M.grad_ckpt = orig_grad_ckpt
        if old_sac_mod is None:
            sys.modules.pop("sr43_sac_ckpt", None)
        else:
            sys.modules["sr43_sac_ckpt"] = old_sac_mod
        for attr in ("_resolve_plan", "dispatch_block", "install_a10_g8_bridge"):
            if hasattr(inkling_ckpt, attr):
                delattr(inkling_ckpt, attr)


if __name__ == "__main__":
    test_static_trunk_meta_bit_exact(torch.device("cpu"))
    print("[PASS] test_static_trunk_meta_bit_exact (CPU, 0.0 ULP)")
    test_fp32_super_segments_fwd_bwd_and_ckpt_resume()
    print("[PASS] test_fp32_super_segments_fwd_bwd_and_ckpt_resume (K=0..4, hd=64/128, ckpt=0/1, n_micro=1/2, inference_mode, ckpt keys & resume)")
    test_compiled_donated_buffers_cpu()
    print("[PASS] test_compiled_donated_buffers_cpu (AOTAutograd donated_buffer=True, K=0..4, zero-copy views, act_ckpt=0/1)")
    test_post_accumulate_hooks_and_a10_dispatch_cpu()
    print("[PASS] test_post_accumulate_hooks_and_a10_dispatch_cpu (Area A8/A9 post_accumulate_grad_hooks + Area A10 dispatch_block)")
    test_a5_a6_and_tuple_cu_compat_cpu()
    print("[PASS] test_a5_a6_and_tuple_cu_compat_cpu (Area A5 _SR37/_G8_LIVE + Area A6 _A6_MLP cache refresh + tuple sample_cu)")
    test_a9_zero1_adam_and_ag_engine_compat_cpu()
    print("[PASS] test_a9_zero1_adam_and_ag_engine_compat_cpu (Area A9 ZeRO1Adam/AG Head-Last + Area A10 sac_full_attn)")
    test_phase2_a3_a5_a10_a11v6_compat_cpu()
    print("[PASS] test_phase2_a3_a5_a10_a11v6_compat_cpu (Area A3 FAR_INPLACE + A5 G8 bridge + A10 SAC full_attn + A11v6 6-tile flat_bounds)")
    if torch.cuda.is_available():
        res = verify_gpu_quick(torch.device("cuda", 0))
        print("[PASS] verify_gpu_quick:", res)
