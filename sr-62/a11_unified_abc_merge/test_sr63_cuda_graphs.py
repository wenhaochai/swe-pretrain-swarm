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
        qk_l2_clip_threshold=16.0,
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
        for cu in cu_list:
            out = meta_eng.refresh(cu)
            ref_ds, ref_de, ref_ls, ref_s1, ref_s2, ref_s3 = M.build_doc_meta(cu, N_cur, 64, 0.5)
            assert torch.equal(out[0], ref_ds), "doc_start mismatch"
            assert torch.equal(out[1], ref_de), "doc_end mismatch"
            assert torch.allclose(out[2], ref_ls, atol=0.0, rtol=0.0), "log_scale mismatch"
            assert torch.equal(out[3], ref_s1), "same1 mismatch"
            assert torch.equal(out[4], ref_s2), "same2 mismatch"
            assert torch.equal(out[5], ref_s3), "same3 mismatch"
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
    """Verify AOTAutograd `donated_buffer=True` (`M.compile_blocks`) with `GraphedTrunkEngine` warmup (`act_ckpt=0/1`)."""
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
        for act_ckpt in (False, True):
            cfg = _make_test_cfg(
                layers=18 if act_ckpt else 6,
                hidden=64,
                inter=96,
                heads=4,
                kv_heads=2,
                head_dim=128 if act_ckpt else 64,
                act_ckpt=act_ckpt,
                seq_len=128,
            )
            m = M.Inkling2Mini(cfg).to(device=device, dtype=torch.float32)
            m.init_weights(seed=11)
            _attach_test_surface_rows(m, device)
            opt = OZ.ShardedInklingMuonH(m, rank=0, world=1, horizon_b2=True, mom_warm_steps=10)
            ids_1d, cu, mx = _sample_varlen_batch(2, 128, cfg["vocab"], cfg["eos_id"], seed=3, device=device)
            # Trigger AOTAutograd backward compile with `saved_tensors_use_once=True` (`donated_buffer=True`)
            m.hidden(ids_1d, cu, mx).sum().backward()
            opt.zero_grads()

            eng = CG.GraphedTrunkEngine(M, m, opt, N_micro=256, eos_id=cfg["eos_id"])
            candidate_params = tuple(p for p in m.parameters() if p.requires_grad and id(p) in eng._param_grad_map)
            eng.meta_engine.refresh(cu)
            meta_full_probe = (
                eng.meta_engine.doc_start.view(256),
                eng.meta_engine.doc_end.view(256),
                eng.meta_engine.log_scale,
                eng.meta_engine.same1,
                eng.meta_engine.same2,
                eng.meta_engine.same3,
                cu,
                None,
                None,
            )
            seg_in = (eng._anchor.detach().requires_grad_(True), ids_1d.detach().clone())
            probe_all_nbs = []
            K = len(eng.full_indices)
            for j in range(K + 1):
                fn = eng.raw_callables[j]
                in_req = tuple(inp for inp in seg_in if inp.requires_grad and inp.numel() > 0)
                probe_outs_detached = None
                active_params = ()
                for w_it in range(2):
                    eng.meta_engine.seed_bounds_cache_for_capture()
                    outs = fn(*seg_in)
                    if j < K and w_it == 0:
                        probe_outs_detached = tuple(t.detach().clone() for t in outs)
                    outs_grad = tuple(o for o in outs if o.requires_grad)
                    go = tuple(torch.zeros_like(o) for o in outs_grad)
                    if w_it == 0:
                        d_probe = torch.autograd.grad(
                            outputs=outs_grad,
                            inputs=in_req + candidate_params,
                            grad_outputs=go,
                            retain_graph=False,
                            only_inputs=True,
                            allow_unused=True,
                        )
                        p_grads = d_probe[len(in_req) :]
                        active_params = tuple(p for p, g in zip(candidate_params, p_grads) if g is not None)
                        assert len(active_params) > 0
                        del d_probe, p_grads
                    else:
                        d_all = torch.autograd.grad(
                            outputs=outs_grad,
                            inputs=in_req + active_params,
                            grad_outputs=go,
                            retain_graph=False,
                            only_inputs=True,
                        )
                        del d_all
                    del outs, outs_grad, go
                if j < K:
                    assert probe_outs_detached is not None
                    with torch.no_grad():
                        q, k, v, rel_states, sinks, q_in, h_mid = probe_outs_detached[:7]
                        eng.meta_engine.seed_bounds_cache_for_capture()
                        attn_out = M._attn_call(m.layers[eng.full_indices[j]], q, k, v, rel_states, sinks, meta_full_probe)
                    seg_in = (
                        attn_out.detach().clone().requires_grad_(True),
                        q_in.detach().clone().requires_grad_(True),
                        h_mid.detach().clone().requires_grad_(True),
                        *(t.detach().clone().requires_grad_(True) for t in probe_all_nbs),
                    )
                    probe_all_nbs.extend(t.detach().clone().requires_grad_(True) for t in probe_outs_detached[7:])
    finally:
        (
            M._MLP_POST_NORMED,
            M._SLIDE_PRE,
            M._FULL_PRE,
            M._ATTN_POST,
            M._MLP_POST,
            M._MSG_GATE,
        ) = saved_fns
        torch._dynamo.reset()


def verify_gpu_quick(device: torch.device) -> dict:
    """Fast `< 1.5s` on-device SM90 `CUDAGraph` capture + replay + `act_ckpt=1` + `inference_mode` verification."""
    assert device.type == "cuda"
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)

    test_static_trunk_meta_bit_exact(device=device)

    results = {}
    saved_fns = (
        M._MLP_POST_NORMED,
        M._SLIDE_PRE,
        M._FULL_PRE,
        M._ATTN_POST,
        M._MLP_POST,
        M._MSG_GATE,
    )
    saved_gl = dict(getattr(IAF, "_GL_STATE", {}))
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
            saved_batches = []
            for m_i in range(2):
                ids_1d, cu, mx = _sample_varlen_batch(2, 256, cfg["vocab"], cfg["eos_id"], seed=20 + m_i, device=device)
                up = torch.randn((N_micro, cfg["hidden"]), device=device, dtype=torch.bfloat16) * 0.05
                saved_batches.append((ids_1d, cu, mx, up))
                h_ref = m_ref.hidden(ids_1d, cu, mx)
                h_cg = m_cg.hidden(ids_1d, cu, mx)
                max_h_diff = max(max_h_diff, float((h_ref.float() - h_cg.float()).abs().max().item()))
                (h_ref.float() * up.float()).sum().backward()
                (h_cg.float() * up.float()).sum().backward()

            grads_ref1 = {n: p.grad.detach().float().clone() for n, p in m_ref.named_parameters() if p.grad is not None}
            opt_ref.zero_grads()
            for ids_1d, cu, mx, up in saved_batches:
                (m_ref.hidden(ids_1d, cu, mx).float() * up.float()).sum().backward()

            max_g_diff = 0.0
            max_self_g_diff = 0.0
            for (n1, p1), (_, p2) in zip(m_ref.named_parameters(), m_cg.named_parameters()):
                if n1 in grads_ref1 and p2.grad is not None:
                    g1 = grads_ref1[n1]
                    denom = max(1.0, float(g1.abs().max().item()))
                    max_g_diff = max(max_g_diff, float((g1 - p2.grad.float()).abs().max().item()) / denom)
                    if p1.grad is not None:
                        max_self_g_diff = max(max_self_g_diff, float((g1 - p1.grad.float()).abs().max().item()) / denom)

            assert max_h_diff <= 5e-3, f"GPU CUDAGraph {label} hidden diff {max_h_diff}"
            assert max_g_diff <= max(1.5e-2, 4.0 * max_self_g_diff), (
                f"GPU CUDAGraph {label} rel grad diff {max_g_diff} (self={max_self_g_diff})"
            )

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
        if hasattr(IAF, "_GL_STATE"):
            IAF._GL_STATE.clear()
            IAF._GL_STATE.update(saved_gl)
        IAF._BOUNDS_CACHE.clear()
        IAF._BOUNDS_OWNER = (None, None, -1, -1)
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    return results


if __name__ == "__main__":
    test_static_trunk_meta_bit_exact(torch.device("cpu"))
    print("[PASS] test_static_trunk_meta_bit_exact (CPU, 0.0 ULP)")
    test_fp32_super_segments_fwd_bwd_and_ckpt_resume()
    print("[PASS] test_fp32_super_segments_fwd_bwd_and_ckpt_resume (K=0..4, hd=64/128, ckpt=0/1, n_micro=1/2, inference_mode, ckpt keys & resume)")
    test_compiled_donated_buffers_cpu()
    print("[PASS] test_compiled_donated_buffers_cpu (AOTAutograd donated_buffer=True, act_ckpt=0/1)")
    if torch.cuda.is_available():
        res = verify_gpu_quick(torch.device("cuda", 0))
        print("[PASS] verify_gpu_quick:", res)
