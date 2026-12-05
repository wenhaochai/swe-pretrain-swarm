"""Rule 12(a)/(d)/(e) FP32 unit, window-exact `micro=2` parity, `inference_mode`, and segment-resume test suite
for Area A10 Part C (`sr59_ckpt_policy.py` + `model.py`).
"""
from __future__ import annotations

import copy
import math
import os
import sys

import torch
import torch.nn.functional as F

SUB_DIR = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else "/workspace/a10_12b_smoke"
sys.path.insert(0, SUB_DIR)

import cuda_kernels as CK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr59_ckpt_policy as CP
import train as TR


def test_planner_invariants():
    # 130M / 300M / 520M must remain 100% untouched (`["none"] * L`)
    for s_key in ("130m", "300m", "520m"):
        sh = CP.LADDER_SHAPES[s_key]
        mcfg = dict(M.CONFIG, layers=sh["layers"], hidden=sh["hidden"], inter=sh["inter"],
                    heads=sh["heads"], kv_heads=sh["kv_heads"], head_dim=sh["head_dim"],
                    checkpoint_loop=bool(sh["act_ckpt"]))
        modes = CP.plan_layer_modes(mcfg, N_micro=sh["micro"] * 32768, mem_cap_gib=68.0)
        assert modes == ["none"] * sh["layers"], f"{s_key} was modified: {modes}"

    # 1.2B priority order: full-attn layers [15, 9, 3] first, then top/boundary/late layers
    sh12 = CP.LADDER_SHAPES["1_2b"]
    mcfg12 = dict(M.CONFIG, layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128,
                  checkpoint_loop=True, full_attn_every=6, full_attn_offset=3, n_layers_per_attn_res_block=3)
    prio = CP.layer_unckpt_priority(mcfg12)
    assert prio[:3] == [15, 9, 3], f"Expected full-attn layers [15, 9, 3] first, got {prio[:3]}"
    assert sorted(prio) == list(range(18))

    # Calibrated HBM monotonicity check across k=0..18 and micro in {1, 2}, including Part B SAC modes
    avail = CP.try_autoload_part_b_modes(M, compile_cuda=False)
    assert {"sac_mm", "sac_post", "mlp_only"}.issubset(set(avail)), f"Missing Part B modes: {avail}"
    ests_m1 = [
        CP.estimate_peak_hbm_gib(mcfg12, N_micro=32768, modes=CP.build_k_unckpt_modes(mcfg12, k), world=8, n_micro=4)
        for k in range(19)
    ]
    assert 31.0 <= ests_m1[0] <= 37.0, f"1.2B split baseline est out of range: {ests_m1[0]:.2f} GiB"
    for k in range(18):
        assert ests_m1[k + 1] > ests_m1[k], f"Non-monotonic HBM estimate at k={k}: {ests_m1}"
    planned_m1 = CP.plan_layer_modes(mcfg12, N_micro=32768, world=8, n_micro=4, available_modes=avail, mem_cap_gib=68.0)
    assert CP.estimate_peak_hbm_gib(mcfg12, 32768, planned_m1, world=8, n_micro=4) <= 68.0
    planned_m2 = CP.plan_layer_modes(mcfg12, N_micro=65536, world=8, n_micro=2, available_modes=avail, mem_cap_gib=68.0)
    assert CP.estimate_peak_hbm_gib(mcfg12, 65536, planned_m2, world=8, n_micro=2) <= 68.0
    m2_synth = CP.build_hybrid_sac_modes(mcfg12, k_primary=3, primary_mode="sac_mm", secondary_mode="mlp_only", k_secondary=1, tertiary_mode="split")
    est_m2_synth = CP.estimate_peak_hbm_gib(mcfg12, 65536, m2_synth, world=8, n_micro=2)
    assert est_m2_synth <= 68.0, f"m2_sac3_mlp1_sp14 exceeded 68 GiB: {est_m2_synth:.2f}"
    print(f"[PASS] planner_invariants: 1.2B m1 split={ests_m1[0]:.2f} GiB, m1 planned={planned_m1.count('sac_mm')}x sac_mm + {planned_m1.count('sac_post')}x sac_post ({CP.estimate_peak_hbm_gib(mcfg12, 32768, planned_m1):.2f} GiB); "
          f"m2 planned={planned_m2.count('mlp_only')}x mlp_only + {planned_m2.count('split')}x split ({CP.estimate_peak_hbm_gib(mcfg12, 65536, planned_m2):.2f} GiB), m2_sac3_mlp1_sp14={est_m2_synth:.2f} GiB")


def test_fp32_fwd_bwd_and_inference_mode():
    device = torch.device("cpu")
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    if hasattr(CP, "bind_inkling_ckpt"):
        CP.bind_inkling_ckpt(M, inkling_ckpt)

    # 6-layer mini trunk exercising full-attn at L3, BlockAttnRes boundaries at L2 & L5, and sliding layers
    mcfg = dict(
        M.CONFIG,
        vocab=256, bos_id=254, eos_id=255, eot_id=-1,
        layers=6, hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32,
        qk_l2_clip_threshold=2.0 * math.sqrt(32.0),
        seq_len=128, sliding_window_size=32, d_rel=16, rel_extent=32,
        sconv_kernel_size=4, loop_start=0, loop_end=6, loop_num_passes=1,
        n_layers_per_attn_res_block=3, checkpoint_loop=True,
        full_attn_every=6, full_attn_offset=3,
        use_split_band=True, use_smear=True, indep_head=True, sublayer_scale=True,
        emb_drop=0.0,
    )
    ref_model = M.Inkling2Mini(mcfg).to(device)
    ref_model.init_weights(7)
    init_sd = copy.deepcopy(ref_model.state_dict())

    g = torch.Generator().manual_seed(99)
    ids_2d = torch.randint(0, 254, (2, 128), generator=g, dtype=torch.long)
    ids_2d[0, 63] = 255  # internal doc boundary
    cu, mx = M.doc_boundaries(ids_2d, eos_id=255)
    ids_1d = ids_2d.reshape(-1)
    dy = torch.randn(ids_1d.numel(), mcfg["hidden"], generator=g, dtype=torch.float32)

    def _run_modes(modes, custom_reg=False):
        m = M.Inkling2Mini(mcfg).to(device)
        m.load_state_dict(copy.deepcopy(init_sd), strict=True)
        assert sorted(m.state_dict().keys()) == sorted(init_sd.keys())
        if custom_reg:
            CP.register_ckpt_mode(
                "test_mlp_only",
                lambda blk, h, nb, msg, mt: torch.utils.checkpoint.checkpoint(blk, h, nb, msg, mt, use_reentrant=False),
            )
        m.set_layer_ckpt_modes(modes)
        m.train()
        out = m.hidden(ids_1d, cu, mx)
        (out * dy).sum().backward()
        grads = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
        return out.detach().clone(), grads

    CP.try_autoload_part_b_modes(M, compile_cuda=False)
    out_split, grads_split = _run_modes(["split"] * 6)
    out_leg, grads_leg = _run_modes(["legacy_split"] * 6 if hasattr(inkling_ckpt, "legacy_split_block") else ["split"] * 6)
    out_none, grads_none = _run_modes(["none"] * 6)
    out_sel, grads_sel = _run_modes(CP.build_k_unckpt_modes(mcfg, k_none=3, fallback_mode="split"))
    out_sac, grads_sac = _run_modes(["sac_post", "mlp_only", "sac_post", "sac_mm", "split", "sac_mm"])
    out_plug, grads_plug = _run_modes(["none", "test_mlp_only", "none", "none", "split", "test_mlp_only"], custom_reg=True)
    CP.MODE_DISPATCH.pop("test_mlp_only", None)

    for tag, (o_c, g_c) in (
        ("legacy_split", (out_leg, grads_leg)),
        ("none", (out_none, grads_none)),
        ("sel_k3", (out_sel, grads_sel)),
        ("part_b_sac_hybrid", (out_sac, grads_sac)),
        ("pluggable", (out_plug, grads_plug)),
    ):
        fwd_diff = (o_c - out_split).abs().max().item()
        bwd_diff = max((g_c[k] - grads_split[k]).abs().max().item() for k in grads_split)
        assert fwd_diff <= 1e-6, f"{tag} forward mismatch: {fwd_diff}"
        assert bwd_diff <= 1e-5, f"{tag} backward mismatch: {bwd_diff}"

    # Verify torch.inference_mode() safety & exact match across modes
    m_inf = M.Inkling2Mini(mcfg).to(device)
    m_inf.load_state_dict(copy.deepcopy(init_sd), strict=True)
    m_inf.eval()
    with torch.inference_mode():
        m_inf.set_layer_ckpt_modes(["split"] * 6)
        y_a = m_inf.hidden(ids_1d, cu, mx)
        m_inf.set_layer_ckpt_modes(["none", "split", "none", "none", "split", "none"])
        y_b = m_inf.hidden(ids_1d, cu, mx)
    assert (y_a - y_b).abs().max().item() == 0.0
    print(f"[PASS] fp32_fwd_bwd_and_inference_mode: fwd_diff={(out_sel - out_split).abs().max().item():.2e}, "
          f"bwd_diff={max((grads_sel[k] - grads_split[k]).abs().max().item() for k in grads_split):.2e}, inf_diff=0.0")


def test_window_exact_micro2_and_segment_resume():
    device = torch.device("cpu")
    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    if hasattr(CP, "bind_inkling_ckpt"):
        CP.bind_inkling_ckpt(M, inkling_ckpt)

    V = 256
    T = 64
    bl = 4
    eos_id = 255
    mcfg = dict(
        M.CONFIG,
        vocab=V, bos_id=254, eos_id=eos_id, eot_id=-1,
        layers=6, hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32,
        qk_l2_clip_threshold=2.0 * math.sqrt(32.0),
        seq_len=T, sliding_window_size=32, d_rel=16, rel_extent=32,
        sconv_kernel_size=4, loop_start=0, loop_end=6, loop_num_passes=1,
        n_layers_per_attn_res_block=3, checkpoint_loop=True,
        full_attn_every=6, full_attn_offset=3,
        use_split_band=True, use_smear=True, indep_head=True, sublayer_scale=True,
        emb_drop=0.0,
    )
    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(0)
    opt = OZ.ShardedInklingMuonH(model, rank=0, world=1, horizon_b2=True, mom_warm_steps=10,
                                 emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15)
    mtp_mod = TR.ToolCallMTPAdapter(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(0)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
    mtp_views = []
    off = 0
    for p in mtp_params:
        fv = mtp_flat_buf[off : off + p.numel()].view_as(p)
        mtp_views.append(fv)
        p.grad = fv
        off += p.numel()
    mtp_opt = torch.optim.AdamW(mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=False)

    mtp_cap_win = 16
    mtp_ws = CK.DenseBF16CEWorkspace(chunk=2 * mtp_cap_win, vocab=V, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False)
    mtp_zero = torch.zeros(2 * mtp_cap_win, dtype=torch.float32, device=device)
    ce_ws = CK.DenseBF16CEWorkspace(chunk=2 * T, vocab=V, hidden=mcfg["hidden"], device=device, world=1)
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad)
    args_stats = [torch.zeros((), dtype=torch.float32), torch.zeros((), dtype=torch.float32)]
    head_works: list = []

    w_lut = torch.tensor([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42], dtype=torch.float32)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool)
    phi_lut = torch.full((V,), -1, dtype=torch.long)
    phi_lut[10:50] = torch.arange(50, 90, dtype=torch.long)

    def run_step_fn(ids_bl, cats_bl, step_1idx, zero_lr=False, micro_override=1):
        cur_m = int(micro_override)
        cur_nm = bl // cur_m
        lr_cur = 0.0 if zero_lr else 0.01
        adam_lr_cur = 0.0 if zero_lr else 0.004
        head_drop_cur = 0.03  # active head dropout to test Philox RNG window-slice exactness!
        micro_inputs, w_tot, w2_tot, w3_tot = CP.prepare_window_exact_micro_inputs(
            ids_bl, cats_bl, cur_m, eos_id, w_lut, 0.10, phi_lut, conj_cat_lut,
            True, 0.12, 0.06, mtp_cat_lut, mtp_cap_win, M.doc_boundaries,
        )
        w_stats = torch.stack([w_tot, w2_tot, w3_tot])
        opt.zero_grads()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_views, mtp_params):
            p.grad = fv
        head_works.clear()
        gW_acc.zero_()
        loss_step = torch.zeros((), dtype=torch.float32)
        W_det = opt.head_act.detach()
        emb_det = model.embed.weight.detach()

        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
            is_last = (m_i == cur_nm - 1)
            h = model.hidden(ids_1d, cu, mx)
            h = CP.apply_window_exact_head_dropout(h, p=head_drop_cur, T=T, training=model.training)
            loss_m = CK.FusedDenseBF16CE.apply(
                h, opt.head_act, tgt_1d, w_m, a_mask_m, w_stats[0], None, 1.0, ce_ws,
                None, None, args_stats, conj_m, 0.10, True, 0.0,
            )
            gW_acc.add_(ce_ws.gW_fp32_pad)
            if is_last:
                opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])
            loss_step = loss_step + loss_m.detach()
            tot_m = loss_m
            if idx2 is not None and idx2.numel() > 0:
                z2 = mtp_mod.head2(h.index_select(0, idx2), emb_det.index_select(0, tgt_1d.index_select(0, idx2)))
                l2 = CK.FusedDenseBF16CE.apply(
                    z2, W_det, tgt_1d.index_select(0, idx2 + 1), w2_sel, mtp_zero[: idx2.numel()],
                    w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                )
                tot_m = tot_m + 0.12 * l2
            if idx3 is not None and idx3.numel() > 0:
                z3 = mtp_mod.head3(
                    h.index_select(0, idx3),
                    emb_det.index_select(0, tgt_1d.index_select(0, idx3)),
                    emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1)),
                )
                l3 = CK.FusedDenseBF16CE.apply(
                    z3, W_det, tgt_1d.index_select(0, idx3 + 2), w3_sel, mtp_zero[: idx3.numel()],
                    w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                )
                tot_m = tot_m + 0.06 * l3
            tot_m.backward()

        st = opt.step(lr_cur, adam_lr_cur, gW_acc, head_works, mom_cd_frac=0.0, batch_mult=1.0, fball_radius_scale=1.0)
        if lr_cur > 0.0:
            mtp_norm = mtp_flat_buf.norm()
            mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
            for grp in mtp_opt.param_groups:
                grp["lr"] = 0.001
            mtp_opt.step()
        return loss_step, 0.0, 1.0, st

    g = torch.Generator().manual_seed(1234)
    b0 = (torch.randint(0, 254, (bl, T), generator=g), torch.randint(0, 9, (bl, T), generator=g, dtype=torch.uint8))
    b1 = (torch.randint(0, 254, (bl, T), generator=g), torch.randint(0, 9, (bl, T), generator=g, dtype=torch.uint8))
    b0[0][1, 29] = eos_id
    b1[0][2, 17] = eos_id

    init_m = copy.deepcopy(model.state_dict())
    init_mtp = copy.deepcopy(mtp_mod.state_dict())

    # Compare step 1 + step 2 under (split, micro=1) vs (selective k=4, micro=2) with head_drop=0.03 + MTP jitter!
    model.set_layer_ckpt_modes(["split"] * 6)
    torch.manual_seed(777)
    l1_m1, _, _, _ = run_step_fn(b0[0], b0[1], step_1idx=1, micro_override=1)
    l2_m1, _, _, _ = run_step_fn(b1[0], b1[1], step_1idx=2, micro_override=1)

    model.load_state_dict(copy.deepcopy(init_m), strict=True)
    mtp_mod.load_state_dict(copy.deepcopy(init_mtp), strict=True)
    opt.reset_from_model()
    opt.zero_grads()
    mtp_opt.state.clear()

    cand_modes = CP.build_k_unckpt_modes(mcfg, k_none=4, fallback_mode="split")
    model.set_layer_ckpt_modes(cand_modes)
    torch.manual_seed(777)
    l1_m2, _, _, _ = run_step_fn(b0[0], b0[1], step_1idx=1, micro_override=2)
    l2_m2, _, _, _ = run_step_fn(b1[0], b1[1], step_1idx=2, micro_override=2)

    dl1 = abs(float(l1_m1.item()) - float(l1_m2.item()))
    dl2 = abs(float(l2_m1.item()) - float(l2_m2.item()))
    assert dl1 <= 1e-6, f"Step-1 window-exact micro=2 dLoss={dl1}"
    assert dl2 <= 1e-5, f"Step-2 window-exact micro=2 dLoss={dl2}"

    # Restore & run full verify_segment_resume (split m=1 -> save at step 1 -> reload & switch to sel_k4 m=2 at step 2!)
    model.load_state_dict(copy.deepcopy(init_m), strict=True)
    mtp_mod.load_state_dict(copy.deepcopy(init_mtp), strict=True)
    opt.reset_from_model()
    opt.zero_grads()
    mtp_opt.state.clear()

    res = CP.verify_segment_resume(
        model=model, opt=opt, mtp_mod=mtp_mod, mtp_opt=mtp_opt,
        run_step_fn=run_step_fn, b0=b0, b1=b1,
        cand_modes=cand_modes, cand_micro=2, base_micro=1,
        seed=0, rank=0, world=1, device=device,
    )
    assert res["resume_ok"], f"verify_segment_resume failed: {res}"
    assert not res["key_diff"], f"key_diff detected: {res}"
    assert res["abs_dloss_resume"] <= 1e-5, f"abs_dloss_resume too high: {res}"
    print(f"[PASS] window_exact_micro2_and_segment_resume: dLoss1={dl1:.2e}, dLoss2={dl2:.2e}, "
          f"resume_dLoss={res['abs_dloss_resume']:.2e}, key_diff={res['key_diff']}")


def test_one_line_install():
    avail = CP.install(M, inkling_ckpt)
    assert "sac_mm" in avail and "sac_post" in avail and "mlp_only" in avail
    mcfg = dict(M.CONFIG)
    mcfg.update(
        vocab_size=256, seq_len=64, sliding_window_size=32, rel_extent=32, d_rel=16,
        layers=6, hidden=128, inter=192, heads=4, kv_heads=2, head_dim=32,
        full_attn_every=3, full_attn_offset=1, checkpoint_loop=False, loop_num_passes=1,
        loop_start=0, loop_end=6,
    )
    m_nockpt = M.Inkling2Mini(mcfg).float().train()
    m_nockpt.init_weights(7)
    x = torch.randint(0, 255, (1, 64))
    cu, mx = M.doc_boundaries(x, eos_id=255)
    out_nockpt = m_nockpt.hidden(x.reshape(-1), cu, mx)
    out_nockpt.sum().backward()

    mcfg_ckpt = dict(mcfg, checkpoint_loop=True)
    m_ckpt = M.Inkling2Mini(mcfg_ckpt).float().train()
    m_ckpt.load_state_dict(m_nockpt.state_dict(), strict=True)
    out_ckpt = m_ckpt.hidden(x.reshape(-1), cu, mx)
    out_ckpt.sum().backward()
    diff = float((out_nockpt.detach() - out_ckpt.detach()).abs().max().item())
    assert diff == 0.0, f"install() fwd diff={diff}"
    print(f"[PASS] one_line_install: avail={avail}, fwd_diff={diff}")


if __name__ == "__main__":
    test_planner_invariants()
    test_fp32_fwd_bwd_and_inference_mode()
    test_window_exact_micro2_and_segment_resume()
    test_one_line_install()
    print("ALL A10 PART C FP32 & RESUME TESTS PASSED")
