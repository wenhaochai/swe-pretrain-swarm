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
            (24, 64, False),  # K = 4 (520M 24L uncheckpointed topology!)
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

            eng_cg = CG.install_graphed_trunk(
                M,
                m_cg,
                opt_cg,
                N_micro=N_micro,
                eos_id=cfg["eos_id"],
                sample_ids_1d=sample_ids,
                sample_cu=sample_cu,
                _dryrun_cpu_capture=True,
            )
            acc_nb_ptrs: list[int] = []
            for j_seg in range(len(eng_cg.full_indices)):
                so_j = eng_cg.segments[j_seg].static_outputs
                si_next = eng_cg.segments[j_seg + 1].static_inputs
                acc_nb_ptrs.extend(t.data_ptr() for t in so_j[7:])
                assert si_next[1].data_ptr() == so_j[5].data_ptr(), "q_in must share static_outputs zero-copy"
                assert si_next[2].data_ptr() == so_j[6].data_ptr(), "h must share static_outputs zero-copy"
                assert [t.data_ptr() for t in si_next[3:]] == acc_nb_ptrs, "all_nbs must share static_outputs zero-copy"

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
                    denom = max(1.0, float(p1.grad.float().abs().max().item()))
                    max_g_diff = max(max_g_diff, float((p1.grad - p2.grad).abs().max().item()) / denom)
            assert max_h_diff <= 1e-6, f"CPU full capture {layers}L hidden diff {max_h_diff}"
            assert max_g_diff <= 1e-5, f"CPU full capture {layers}L rel grad diff {max_g_diff}"
            CG.uninstall_graphed_trunk(m_cg, opt_cg)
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
    """Verify Area A9 (`use_zero1_adam=True` `ZeRO1AdamController` + `SR27AsyncAllGatherEngine` Head-Last overlap)
    composes bit-for-bit with `GraphedTrunkEngine` capture, replay, backward hooks, and uninstall."""
    device = torch.device("cpu")
    cfg = _make_test_cfg(layers=6, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, seq_len=128)
    N_micro = 2 * 128
    m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_ref.init_weights(seed=77)
    opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
    m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
    m_cg.init_weights(seed=77)
    opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

    # Simulate `Area A9` (`use_zero1_adam=True` + `ZeRO1AdamController` + `SR27AsyncAllGatherEngine`)
    emb = opt_cg.emb
    non_2d = list(opt_cg.non_2d)
    V, D = emb.shape

    class _MockZeRO1Adam:
        def __init__(self) -> None:
            self.emb_g_pad = torch.zeros((V + 8, D), dtype=torch.float32, device=device)
            self.emb_g_view = self.emb_g_pad[:V]
            emb.grad = self.emb_g_view
            self.non2d_numels = [int(p.numel()) for p in non_2d]
            tot = sum(self.non2d_numels)
            self.non2d_g_pad = torch.zeros(max(1, tot + 8), dtype=torch.float32, device=device)
            self._non2d_grad_views: list[torch.Tensor] = []
            off = 0
            for p, n in zip(non_2d, self.non2d_numels):
                fv = self.non2d_g_pad[off : off + n].view_as(p)
                self._non2d_grad_views.append(fv)
                p.grad = fv
                off += n
            self.non2d_numel = tot
            self.wait_ag_calls = 0
            self.emb_rs_snapshot: torch.Tensor | None = None
            self.non2d_rs_snapshot: torch.Tensor | None = None

        def wait_all_gather(self) -> None:
            self.wait_ag_calls += 1

        def zero_grads(self) -> None:
            self.wait_all_gather()
            self.emb_g_pad.zero_()
            emb.grad = self.emb_g_view
            self.non2d_g_pad.zero_()
            for fv, p in zip(self._non2d_grad_views, non_2d):
                p.grad = fv

        def on_emb_grad_ready(self, _param: torch.Tensor) -> None:
            # Must fire AFTER all `non_2d` and `emb` grads are accumulated in `segments[0]` backward
            self.emb_rs_snapshot = self.emb_g_view.detach().clone()
            self.non2d_rs_snapshot = self.non2d_g_pad[: self.non2d_numel].detach().clone()

    class _MockAGEngine:
        def __init__(self) -> None:
            self._defer_mlp_ag = True
            self._pre_mlp_armed = True
            self._active_attn_first = True
            self._pending_b0 = True
            self._pending_b0_l0 = True
            self._pending_b0_rest = True
            self._pending_b1 = True
            self._pending_b2 = True
            self._pending_head = True
            self._deferred_a6_refresh = object()
            self.events: list[str] = []

        def _disarm_pre_mlp_hook(self) -> None:
            self._pre_mlp_armed = False
            self.events.append("disarm_pre_mlp")

        def wait_b0(self) -> None:
            if self._pending_b0:
                self._pending_b0 = False
                self.events.append("wait_b0")

        def wait_b0_l0(self) -> None:
            if self._pending_b0_l0:
                self._pending_b0_l0 = False
                self.events.append("wait_b0_l0")

        def wait_b0_rest(self) -> None:
            if self._pending_b0_rest:
                self._pending_b0_rest = False
                self.events.append("wait_b0_rest")

        def wait_b1(self) -> None:
            if self._pending_b1:
                self._pending_b1 = False
                self.events.append("wait_b1")

        def wait_b2(self) -> None:
            if self._pending_b2:
                self._pending_b2 = False
                self.events.append("wait_b2")

        def wait_head(self) -> None:
            if self._pending_head:
                self._pending_head = False
                self.events.append("wait_head")

        def _flush_deferred_a6_refresh(self) -> None:
            self._deferred_a6_refresh = None
            self.events.append("flush_a6")

        def has_pending(self) -> bool:
            return bool(
                self._pending_b0
                or self._pending_b0_l0
                or self._pending_b0_rest
                or self._pending_b1
                or self._pending_b2
                or self._pending_head
                or (self._deferred_a6_refresh is not None)
            )

        def wait_muon_ready(self) -> None:
            if self._pre_mlp_armed:
                self._disarm_pre_mlp_hook()
            self.wait_b2()
            self.wait_b1()
            self.wait_b0()
            self.wait_b0_l0()
            self.wait_b0_rest()
            if self._deferred_a6_refresh is not None:
                self._flush_deferred_a6_refresh()
            self._active_attn_first = False

        def finish_all(self) -> None:
            if self._pre_mlp_armed:
                self._disarm_pre_mlp_hook()
            self.wait_head()
            self.wait_b0()
            self.wait_b0_l0()
            self.wait_b0_rest()
            self.wait_b1()
            self.wait_b2()
            if self._deferred_a6_refresh is not None:
                self._flush_deferred_a6_refresh()
            self._active_attn_first = False

    z1 = _MockZeRO1Adam()
    ag = _MockAGEngine()
    opt_cg.use_zero1_adam = True
    opt_cg.zero1_adam = z1
    opt_cg.adam_flat_buf = None
    opt_cg._adam_flat_views = []
    opt_cg._ag_engine = ag
    opt_cg.finish_async_ag = lambda: (ag.finish_all(), z1.wait_all_gather())

    def _a9_zero_grads() -> None:
        for p in opt_cg.muon_params:
            p.grad = None
        z1.zero_grads()

    opt_cg.zero_grads = _a9_zero_grads
    emb_hook = emb.register_post_accumulate_grad_hook(z1.on_emb_grad_ready)
    try:
        s_ids, s_cu, _ = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=701, device=device)
        eng = CG.install_graphed_trunk(
            M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
            sample_ids_1d=s_ids, sample_cu=s_cu, warmup_iters=1, _dryrun_cpu_capture=True,
        )
        assert ag._defer_mlp_ag is False, "Expected capture to force Largest-First + Head-Last (_defer_mlp_ag=False)"
        assert eng._saved_ag_defer_mlp is True

        ids_1, cu_1, mx_1 = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=702, device=device)
        g_out = torch.randn(N_micro, cfg["hidden"], dtype=torch.float32, device=device)

        # Reference eager step
        opt_ref.zero_grads()
        h_ref = m_ref.hidden(ids_1, cu_1, mx_1)
        (h_ref * g_out).sum().backward()

        # Simulate post-`opt.step()` async AllGather pending on side stream (`b0, b1, b2` + `head`)
        opt_cg.zero_grads()
        ag.events.clear()
        ag._pending_b0 = True
        ag._pending_b1 = True
        ag._pending_b2 = True
        ag._pending_head = True
        ag._deferred_a6_refresh = object()
        z1.emb_rs_snapshot = None
        z1.non2d_rs_snapshot = None

        h_cg = eng.run_hidden(ids_1, cu_1, mx_1)
        # Trunk buckets + deferred A6 refresh waited BEFORE trunk replay, while `_pending_head` waited AT EXIT of `run_hidden`!
        assert not (ag._pending_b0 or ag._pending_b1 or ag._pending_b2), "Expected trunk AG buckets waited before replay"
        assert ag._deferred_a6_refresh is None, "Expected deferred A6 refresh flushed before replay"
        assert ag._pending_head is False, "Expected Head-Last (`_pending_head`) waited at exit of run_hidden before lm_head/A7"
        assert ag.events.index("wait_b0") < ag.events.index("wait_head"), f"Expected wait_head after trunk wait_b0, got {ag.events}"
        assert torch.equal(h_ref, h_cg), f"h mismatch: {(h_ref - h_cg).abs().max().item()}"

        (h_cg * g_out).sum().backward()
        assert z1.emb_rs_snapshot is not None and z1.non2d_rs_snapshot is not None, "Expected _on_emb_grad_ready hook"
        ref_non2d_flat = torch.cat([p.grad.detach().reshape(-1) for p in opt_ref.non_2d])
        assert torch.allclose(z1.emb_rs_snapshot, opt_ref.emb.grad, atol=1e-6, rtol=1e-6), (
            f"emb grad mismatch at RS launch: {(z1.emb_rs_snapshot - opt_ref.emb.grad).abs().max().item()}"
        )
        assert torch.allclose(z1.non2d_rs_snapshot, ref_non2d_flat, atol=1e-6, rtol=1e-6), (
            f"non_2d grad mismatch at RS launch: {(z1.non2d_rs_snapshot - ref_non2d_flat).abs().max().item()}"
        )
        for p_r, p_c in zip(opt_ref.muon_params, opt_cg.muon_params):
            assert torch.allclose(p_r.grad, p_c.grad, atol=1e-6, rtol=1e-6)

        # Uninstall without passing `opt` explicitly — must still restore `_defer_mlp_ag`, `USE_CUDA_GRAPHS`, and `opt.zero_grads`
        assert getattr(M, "USE_CUDA_GRAPHS", False) is True
        CG.uninstall_graphed_trunk(m_cg)
        assert getattr(M, "USE_CUDA_GRAPHS", True) is False
        assert ag._defer_mlp_ag is True, "Expected uninstall_graphed_trunk to restore ag._defer_mlp_ag"
        assert not getattr(opt_cg, "_sr63_patched_zero_grads", False)
    finally:
        emb_hook.remove()


def test_phase2_a3_a5_a10_a11v6_compat_cpu() -> None:
    """Verify Phase-2 convergence:
      - `Area A11 Part A v6`: 6-pair `_TILE_PAIRS` (`(64, 128)` included) + 9-slice `flat_bounds` 1-copy fast path;
      - `Area A3`: `FAR_INPLACE = True` (`meta[8] = max_seqlen` without preseed; `meta[8] = None` & 0 `_far_index` with preseed);
      - `Area A10`: `sr43_sac_ckpt` (`sac_full_attn_pre` + `sac_full_attn_post` on full-attention layers, `M.USE_CUDA_GRAPHS`);
      - `Area A5`: `install_a10_g8_bridge()` sync.
    """
    import sys as _sys
    import types as _types
    import inkling_attn_fused as _iaf

    device = torch.device("cpu")
    assert (64, 128) in CG._TILE_PAIRS and len(CG._TILE_PAIRS) == 6

    # 1. Verify `StaticTrunkMeta.refresh` with `FAR_INPLACE = True` (both with and without `flat_bounds` preseed)
    meta_eng = CG.StaticTrunkMeta(M, N=256, n_floor=64, alpha=0.25, window=64, rel_ext=64, device=device)
    assert tuple(meta_eng._sl_bounds_flat.shape) == (70,)
    _, cu, mx = _sample_varlen_batch(2, 128, 128, 3, seed=901, device=device)
    had_fi = hasattr(_iaf.InklingAttnFused, "FAR_INPLACE")
    old_fi = getattr(_iaf.InklingAttnFused, "FAR_INPLACE", False)
    had_ks = hasattr(_iaf, "KERNEL_SET")
    old_ks = getattr(_iaf, "KERNEL_SET", "gd_joint_opt")
    old_pipe = CG._A11_PIPE
    _iaf.InklingAttnFused.FAR_INPLACE = True
    _iaf.KERNEL_SET = "gd_joint_opt"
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
        }
        _iaf._BOUNDS_CACHE.clear()
        m_with_pre = meta_eng.refresh(cu_pre, max_seqlen=mx)
        assert m_with_pre[8] is None, f"Expected meta[8] is None under FAR_INPLACE with preseed, got {m_with_pre[8]}"
        assert far_idx_calls[0] == 0 and ("far", 64) not in _iaf._BOUNDS_CACHE
        kv64_128, qh128 = _iaf._BOUNDS_CACHE[(256, True, 64, 64, 128)]
        assert int(kv64_128[0].item()) == 65 and int(qh128[0].item()) == 69

        # Under KERNEL_SET == "v2_base", `_is_a3_far_inplace()` must return False even if `FAR_INPLACE = True`
        _iaf.KERNEL_SET = "v2_base"
        assert CG._is_a3_far_inplace() is False
        m_v2_base = meta_eng.refresh(cu, max_seqlen=mx)
        assert m_v2_base[8] is None
    finally:
        CG._A11_PIPE = old_pipe
        if had_fi:
            _iaf.InklingAttnFused.FAR_INPLACE = old_fi
        else:
            delattr(_iaf.InklingAttnFused, "FAR_INPLACE")
        if had_ks:
            _iaf.KERNEL_SET = old_ks
        elif hasattr(_iaf, "KERNEL_SET"):
            delattr(_iaf, "KERNEL_SET")
        _iaf._BOUNDS_CACHE.clear()

    # 2. Verify `Area A10` (`sr43_sac_ckpt.sac_full_attn_pre` / `sac_full_attn_post`) + `Area A5` (`install_a10_g8_bridge`)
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

    def _sac_plan(_M, _blk, _h, _msg):
        return tuple("sac_mm" for _ in range(8))

    def _sac_dispatch(M_mod, blk, h, nbs, msg, meta):
        q, k, v, rel, sk, q_in = inkling_ckpt._pre(M_mod, blk, h, nbs, msg, meta)
        ao = inkling_ckpt._attn(M_mod, blk, q, k, v, rel, sk, meta)
        return inkling_ckpt._post(M_mod, blk, ao, q_in, h, nbs, msg, meta)

    orig_grad_ckpt = M.grad_ckpt
    old_sac_mod = _sys.modules.get("sr43_sac_ckpt")
    _sys.modules["sr43_sac_ckpt"] = mock_sac
    inkling_ckpt._resolve_plan = _sac_plan
    inkling_ckpt.dispatch_block = _sac_dispatch
    inkling_ckpt.install_a10_g8_bridge = lambda: sac_calls.__setitem__("bridge", sac_calls["bridge"] + 1)
    M.grad_ckpt = lambda fn, *a, **kw: _sac_dispatch(M, fn, *a) if isinstance(fn, M.Block) and not kw else orig_grad_ckpt(fn, *a, **kw)
    try:
        s_ids, s_cu, s_mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=902, device=device)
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
            _sys.modules.pop("sr43_sac_ckpt", None)
        else:
            _sys.modules["sr43_sac_ckpt"] = old_sac_mod
        for attr in ("_resolve_plan", "dispatch_block", "install_a10_g8_bridge"):
            if hasattr(inkling_ckpt, attr):
                delattr(inkling_ckpt, attr)


def test_zero_edit_stock_model_dispatch_cpu() -> None:
    """Verify Mode A zero-`model.py`-edit contract: `install_graphed_trunk` binds `model.hidden`
    directly on an unmodified stock `Inkling2Mini` (whose `hidden` method has NO `_cuda_graph_engine`
    lookup and NO `prebuilt_meta` kwarg), routes training `N == N_micro` calls through `engine.run_hidden`,
    falls back cleanly for `inference_mode()`, `eval()`, `num_passes != 1`, or `N != N_micro`, and
    restores `"hidden" not in model.__dict__` on `uninstall_graphed_trunk`.
    """
    device = torch.device("cpu")
    cfg = _make_test_cfg(layers=6, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=False, seq_len=128)
    N_micro = 2 * 128

    class _ZeroEditStockInkling(M.Inkling2Mini):
        # Exact signature & body of stock `v1_130m/model.py:Inkling2Mini.hidden` (no `_cuda_graph_engine`, no `prebuilt_meta`)
        def hidden(self, ids: torch.Tensor, cu_seqlens: torch.Tensor, max_seqlen: int = 0, num_passes=None):
            if isinstance(cu_seqlens, tuple):
                cu_seqlens, max_seqlen = cu_seqlens
            return super().hidden(ids, cu_seqlens, max_seqlen, num_passes=num_passes)

    m_ref = _ZeroEditStockInkling(cfg).to(device=device, dtype=torch.float32)
    m_ref.init_weights(seed=101)
    m_cg = _ZeroEditStockInkling(cfg).to(device=device, dtype=torch.float32)
    m_cg.init_weights(seed=101)
    opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
    opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

    assert "hidden" not in m_cg.__dict__
    s_ids, s_cu, _ = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=1001, device=device)
    eng = CG.install_graphed_trunk(
        M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
        sample_ids_1d=s_ids, sample_cu=(s_cu, 128), warmup_iters=1, _dryrun_cpu_capture=True,
    )
    assert "hidden" in m_cg.__dict__

    run_calls = [0]
    orig_run_hidden = eng.run_hidden

    def _counted_run_hidden(*a, **kw):
        run_calls[0] += 1
        return orig_run_hidden(*a, **kw)

    eng.run_hidden = _counted_run_hidden

    # 1. Calling `m_cg.hidden(ids, (cu, mx))` on unmodified stock model class MUST dispatch to `eng.run_hidden`!
    ids_1, cu_1, mx_1 = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=1002, device=device)
    g_out = torch.randn(N_micro, cfg["hidden"], dtype=torch.float32, device=device)
    opt_ref.zero_grads()
    opt_cg.zero_grads()
    h_ref = m_ref.hidden(ids_1, (cu_1, mx_1))
    h_cg = m_cg.hidden(ids_1, (cu_1, mx_1))
    assert run_calls[0] == 1, f"Expected 1 graphed dispatch via bound m_cg.hidden, got {run_calls[0]}"
    assert torch.equal(h_ref, h_cg), f"Zero-edit stock model h mismatch: {(h_ref - h_cg).abs().max().item()}"
    (h_ref * g_out).sum().backward()
    (h_cg * g_out).sum().backward()
    for p_r, p_c in zip(m_ref.parameters(), m_cg.parameters()):
        if p_r.grad is not None:
            assert torch.allclose(p_r.grad, p_c.grad, atol=1e-6, rtol=1e-6)

    # 2. `eval()` + `torch.inference_mode()` with a different N MUST bypass graph cleanly without TypeError on `prebuilt_meta`
    m_ref.eval()
    m_cg.eval()
    ids_ev, cu_ev, mx_ev = _sample_varlen_batch(1, 64, cfg["vocab"], cfg["eos_id"], seed=1003, device=device)
    with torch.inference_mode():
        h_ev_ref = m_ref.hidden(ids_ev, cu_ev, mx_ev)
        h_ev_cg = m_cg.hidden(ids_ev, cu_ev, mx_ev)
        l_ref = M._M(m_ref, None, device, cfg["seq_len"]).logits(ids_ev.view(1, 64))
        l_cg = M._M(m_cg, None, device, cfg["seq_len"]).logits(ids_ev.view(1, 64))
    assert run_calls[0] == 1, "Expected inference_mode() eval call to bypass graphed trunk"
    assert torch.equal(h_ev_ref, h_ev_cg) and torch.equal(l_ref, l_cg)
    m_cg.train()

    # 3. `uninstall_graphed_trunk` MUST remove instance-bound `"hidden"` from `m_cg.__dict__` cleanly
    CG.uninstall_graphed_trunk(m_cg, opt_cg)
    assert "hidden" not in m_cg.__dict__, "Expected instance 'hidden' removed on uninstall_graphed_trunk"
    assert getattr(m_cg, "_cuda_graph_engine", None) is None


def test_stripped_host_sac_full_compat_cpu() -> None:
    """Verify `@nanotb-host` stripped fixed-mode `sac_full` port (`w7880`/`w8502`, `#aad67c1 #33` item 5):
    `_ICKPT` / `sr43_sac_ckpt` omits `_resolve_plan`, `dispatch_block`, `sac_full_attn_pre`, and `sac_full_attn_post`,
    keeping ONLY `sac_full_block` + `(_sac_attn_post_and_residual, _sac_mlp_norm, _sac_mlp_sac_mm_exec)` (both with
    and without `save_sc` kwargs, and both in `inkling_ckpt` and `sr43_sac_ckpt`). `GraphedTrunkEngine` must execute
    zero `_torch_ckpt` replays across sliding and full-attention layers and match eager `sac_full` bit-for-bit, while
    preserving `"sr43_sac_ckpt"` in `_full_block_pre.__code__.co_consts` and `_full_block_post.__code__.co_consts`.
    """
    import sys as _sys
    import types as _types

    assert "sr43_sac_ckpt" in CG._full_block_pre.__code__.co_consts
    assert "sr43_sac_ckpt" in CG._full_block_post.__code__.co_consts

    device = torch.device("cpu")
    cfg = _make_test_cfg(layers=8, hidden=64, inter=96, heads=4, kv_heads=2, head_dim=64, act_ckpt=True, seq_len=128)
    N_micro = 2 * 128

    for place_in_ickpt in (False, True):
        for fixed_no_savesc_kw in (False, True):
            m_ref = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_ref.init_weights(seed=121)
            m_cg = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m_cg.init_weights(seed=121)
            opt_ref = OZ.ShardedInklingMuonH(m_ref, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
            opt_cg = OZ.ShardedInklingMuonH(m_cg, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)

            counts = {"sfb": 0, "apar": 0, "mnorm": 0, "smm": 0, "torch_ckpt": 0}

            def _apar_body(M_mod, blk, attn_out, q_in, h, nbs, same1, same2, same3, dtype, _fused):
                counts["apar"] += 1
                a_f32 = M_mod._ATTN_POST(
                    attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
                    blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
                )
                if blk.is_block_boundary:
                    nbr = M_mod.unweighted_rms_norm_f32(h, blk.eps).to(dtype)
                    mlp_blocks = [*nbs, nbr]
                    res = a_f32
                else:
                    nbr = None
                    mlp_blocks = nbs
                    res = h.float() + a_f32
                return res, mlp_blocks, nbr

            if fixed_no_savesc_kw:
                def _apar(M_mod, blk, attn_out, q_in, h, nbs, same1, same2, same3, dtype, fused):
                    return _apar_body(M_mod, blk, attn_out, q_in, h, nbs, same1, same2, same3, dtype, fused)

                def _smm(M_mod, blk, m_h, residual, same1, same2, same3, dtype):
                    counts["smm"] += 1
                    m_f32 = M_mod._MLP_POST_NORMED(
                        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                    )
                    return (residual + m_f32).to(dtype)
            else:
                def _apar(M_mod, blk, attn_out, q_in, h, nbs, same1, same2, same3, dtype, fused, save_sc=True):
                    assert save_sc is True
                    return _apar_body(M_mod, blk, attn_out, q_in, h, nbs, same1, same2, same3, dtype, fused)

                def _smm(M_mod, blk, m_h, residual, same1, same2, same3, dtype, save_sc=True):
                    assert save_sc is True
                    counts["smm"] += 1
                    m_f32 = M_mod._MLP_POST_NORMED(
                        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
                        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
                    )
                    return (residual + m_f32).to(dtype)

            def _mnorm(M_mod, blk, mlp_blocks, residual, _msg, dtype, _fused):
                counts["mnorm"] += 1
                if blk.mlp_res_query is None:
                    m_in = residual.to(dtype)
                else:
                    m_in = M_mod._BLOCK_AR(mlp_blocks, residual, blk.mlp_res_query, blk.eps)
                return M_mod.rms_norm_f32(m_in, blk.post_attention_layernorm, blk.eps).to(dtype)

            def _sfb(M_mod, blk, h, nbs, msg, meta):
                counts["sfb"] += 1
                _, _, _, same1, same2, same3, _, _, _ = meta
                dtype = h.dtype
                fused = M_mod._fused_ar(h)
                q, k, v, rel, sk, q_in = inkling_ckpt._pre(M_mod, blk, h, nbs, msg, meta)
                ao = inkling_ckpt._attn(M_mod, blk, q, k, v, rel, sk, meta)
                res, mlp_blocks, nbr = _apar(M_mod, blk, ao, q_in, h, nbs, same1, same2, same3, dtype, fused)
                m_h = _mnorm(M_mod, blk, mlp_blocks, res, msg, dtype, fused)
                out = _smm(M_mod, blk, m_h, res, same1, same2, same3, dtype)
                return out, nbr

            orig_grad_ckpt = M.grad_ckpt
            orig_cg_tckpt = CG._torch_ckpt
            old_sac_mod = _sys.modules.get("sr43_sac_ckpt")

            def _forbid_tckpt(fn, *a, **kw):
                counts["torch_ckpt"] += 1
                return orig_cg_tckpt(fn, *a, **kw)

            CG._torch_ckpt = _forbid_tckpt
            if place_in_ickpt:
                _sys.modules.pop("sr43_sac_ckpt", None)
                target_mod = inkling_ckpt
            else:
                target_mod = _types.ModuleType("sr43_sac_ckpt")
                _sys.modules["sr43_sac_ckpt"] = target_mod
            target_mod.sac_full_block = _sfb
            target_mod._sac_attn_post_and_residual = _apar
            target_mod._sac_mlp_norm = _mnorm
            target_mod._sac_mlp_sac_mm_exec = _smm
            M.grad_ckpt = (
                lambda fn, *a, **kw: _sfb(M, fn, *a)
                if isinstance(fn, M.Block) and not kw
                else orig_grad_ckpt(fn, *a, **kw)
            )
            try:
                assert not hasattr(inkling_ckpt, "_resolve_plan")
                assert not hasattr(inkling_ckpt, "dispatch_block")
                # Verify `ckpt_mode = "split"` (module attr, closure cell, or stock `split_block`) suppresses `_stripped_sac_mod` cleanly
                inkling_ckpt.ckpt_mode = "split"
                assert CG._stripped_sac_mod(M) is None
                delattr(inkling_ckpt, "ckpt_mode")
                saved_gckpt = M.grad_ckpt

                def _make_closure_gckpt(ckpt_mode: str):
                    def _closure_gckpt(fn, *args, use_reentrant=False, **kw):
                        if isinstance(fn, M.Block) and not kw:
                            if ckpt_mode == "sac_full":
                                return target_mod.sac_full_block(M, fn, *args)
                            return inkling_ckpt.split_block(M, fn, *args)
                        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=use_reentrant, **kw)
                    return _closure_gckpt

                M.grad_ckpt = _make_closure_gckpt("split")
                assert CG._stripped_sac_mod(M) is None
                M.grad_ckpt = _make_closure_gckpt("sac_full")
                assert CG._stripped_sac_mod(M) is target_mod
                inkling_ckpt.patch(M)
                assert CG._stripped_sac_mod(M) is None
                M.grad_ckpt = saved_gckpt
                assert CG._stripped_sac_mod(M) is target_mod
                # Also test dynamic `sys.modules["inkling_ckpt"]` swap with NO `.STATS` attribute when `sr43_sac_ckpt` holds `sac_full`
                old_sys_ic = _sys.modules.get("inkling_ckpt")
                if not place_in_ickpt:
                    ic_no_stats = _types.ModuleType("inkling_ckpt")
                    ic_no_stats._pre = inkling_ckpt._pre
                    ic_no_stats._attn = inkling_ckpt._attn
                    ic_no_stats._post = inkling_ckpt._post
                    ic_no_stats.FORCE_FP32_MLP = False
                    _sys.modules["inkling_ckpt"] = ic_no_stats
                    assert not hasattr(ic_no_stats, "STATS")
                s_ids, s_cu, _ = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=1201, device=device)
                eng = CG.install_graphed_trunk(
                    M, m_cg, opt_cg, N_micro=N_micro, eos_id=cfg["eos_id"],
                    sample_ids_1d=s_ids, sample_cu=s_cu, warmup_iters=1, _dryrun_cpu_capture=True,
                )
                assert getattr(M, "_SR63_GRAPHED_ACTIVE", False) is True
                assert counts["torch_ckpt"] == 0, f"Expected 0 _torch_ckpt calls during capture, got {counts['torch_ckpt']}"

                ids_1, cu_1, mx_1 = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=1202, device=device)
                g_out = torch.randn(N_micro, cfg["hidden"], dtype=torch.float32, device=device)
                opt_ref.zero_grads()
                opt_cg.zero_grads()
                h_ref = m_ref.hidden(ids_1, cu_1, mx_1)
                counts["sfb"] = counts["apar"] = counts["mnorm"] = counts["smm"] = 0
                h_cg = m_cg.hidden(ids_1, cu_1, mx_1)
                assert counts["torch_ckpt"] == 0, f"Expected 0 _torch_ckpt calls on replay, got {counts['torch_ckpt']}"
                # 8 layers (`full_every=6`, `L5` & `L7` full -> `K=2` full, `6` sliding)
                n_full = len(eng.full_indices)
                n_slide = len(m_cg.layers) - n_full
                assert counts["sfb"] == n_slide, f"Expected {n_slide} sliding sac_full_block calls, got {counts['sfb']}"
                assert counts["apar"] == len(m_cg.layers), f"Expected {len(m_cg.layers)} _apar calls, got {counts['apar']}"
                assert torch.equal(h_ref, h_cg), f"Stripped sac_full h mismatch: {(h_ref - h_cg).abs().max().item()}"
                (h_ref * g_out).sum().backward()
                (h_cg * g_out).sum().backward()
                for p_r, p_c in zip(m_ref.parameters(), m_cg.parameters()):
                    if p_r.grad is not None:
                        assert torch.allclose(p_r.grad, p_c.grad, atol=1e-6, rtol=1e-6)
                CG.uninstall_graphed_trunk(m_cg, opt_cg)
                assert getattr(M, "_SR63_GRAPHED_ACTIVE", True) is False
            finally:
                CG._torch_ckpt = orig_cg_tckpt
                M.grad_ckpt = orig_grad_ckpt
                if "old_sys_ic" in locals() and old_sys_ic is not None:
                    _sys.modules["inkling_ckpt"] = old_sys_ic
                if hasattr(inkling_ckpt, "ckpt_mode"):
                    delattr(inkling_ckpt, "ckpt_mode")
                if place_in_ickpt:
                    for attr in (
                        "sac_full_block",
                        "_sac_attn_post_and_residual",
                        "_sac_mlp_norm",
                        "_sac_mlp_sac_mm_exec",
                    ):
                        if hasattr(inkling_ckpt, attr):
                            delattr(inkling_ckpt, attr)
                if old_sac_mod is None:
                    _sys.modules.pop("sr43_sac_ckpt", None)
                else:
                    _sys.modules["sr43_sac_ckpt"] = old_sac_mod


if __name__ == "__main__":
    test_static_trunk_meta_bit_exact(torch.device("cpu"))
    print("[PASS] test_static_trunk_meta_bit_exact (CPU, 0.0 ULP)")
    test_fp32_super_segments_fwd_bwd_and_ckpt_resume()
    print("[PASS] test_fp32_super_segments_fwd_bwd_and_ckpt_resume (K=0..4, hd=64/128, ckpt=0/1, n_micro=1/2, inference_mode, ckpt keys & resume)")
    test_compiled_donated_buffers_cpu()
    print("[PASS] test_compiled_donated_buffers_cpu (AOTAutograd donated_buffer=True, act_ckpt=0/1)")
    test_post_accumulate_hooks_and_a10_dispatch_cpu()
    print("[PASS] test_post_accumulate_hooks_and_a10_dispatch_cpu (Area A8/A9 post_accumulate_grad_hooks + Area A10 dispatch_block)")
    test_a5_a6_and_tuple_cu_compat_cpu()
    print("[PASS] test_a5_a6_and_tuple_cu_compat_cpu (Area A5 _SR37/_G8_LIVE + Area A6 _A6_MLP cache refresh + tuple sample_cu)")
    test_a9_zero1_adam_and_ag_engine_compat_cpu()
    print("[PASS] test_a9_zero1_adam_and_ag_engine_compat_cpu (Area A9 ZeRO1AdamController + SR27AsyncAllGatherEngine Head-Last)")
    test_phase2_a3_a5_a10_a11v6_compat_cpu()
    print("[PASS] test_phase2_a3_a5_a10_a11v6_compat_cpu (Area A3 FAR_INPLACE + A5 G8 bridge + A10 SAC full_attn + A11v6 6-tile flat_bounds)")
    test_zero_edit_stock_model_dispatch_cpu()
    print("[PASS] test_zero_edit_stock_model_dispatch_cpu (0-byte-diff stock model.py instance binding + inference_mode + clean uninstall)")
    test_stripped_host_sac_full_compat_cpu()
    print("[PASS] test_stripped_host_sac_full_compat_cpu (stripped host w7880/w8502 sac_full zero-replay 0.0-ULP parity)")
    if torch.cuda.is_available():
        res = verify_gpu_quick(torch.device("cuda", 0))
        print("[PASS] verify_gpu_quick:", res)
