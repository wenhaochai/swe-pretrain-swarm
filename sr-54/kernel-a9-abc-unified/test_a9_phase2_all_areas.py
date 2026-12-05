#!/usr/bin/env python3
"""Comprehensive Phase-2 Multi-Rank (`world=4`, Gloo FP32) Cross-Area Integration & Stream-Race Poison Suite:
  - Area A6 (`@sr-41` `sr41_mlp_packed.py` packed `[2*I, D]` MLP slab + `_ws_dirty`)
  - Area A7 (`@sr-25` async MTP gradient `all_reduce` on `opt.pg_ctrl` during backward)
  - Area A8 (`@sr-52` `sr52_muon_ns.py` v4 + `@sr-26` `sr26_optim_elem.py` v3.1 `@8b92463e8`)
  - Area A9 (`/workspace/a9_abc_unified/`: `Part A v4 + Part B v7.2 + Part C v2.1` with `zero1_adam=True`)
  - Area A10 (`@sr-42` `inkling_ckpt.dispatch_block` + `@sr-59` `sr43_sac_ckpt` `sac_mm` / `sac_post` / `mlp_only`)
  - Area A11 (`@sr-63` `sr63_cuda_graphs.py` `GraphedTrunkEngine` capture + `run_hidden` + graphed backward)
  - Deterministic `NaN` async-stream poison tests proving zero stale-weight / stream-race reads across both
    `Attention-First` (`b0_L0` / `b0_rest` + `Area A6` slice refresh) and `GraphedTrunkEngine.run_hidden` (`muon_wait` + `Head-Last`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import traceback

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _extract_git_file(repo: str, ref_path: str, dst: str) -> None:
    blob = subprocess.check_output(["git", "-C", repo, "show", ref_path])
    with open(dst, "wb") as f:
        f.write(blob)


def _build_phase2_sandbox(tmp_dir: str) -> None:
    # Start from `/workspace/a9_abc_unified`
    for fn in os.listdir("/workspace/a9_abc_unified"):
        src = os.path.join("/workspace/a9_abc_unified", fn)
        if os.path.isfile(src) and fn.endswith(".py"):
            shutil.copy2(src, os.path.join(tmp_dir, fn))

    repo = "/workspace/forum"
    # Pull Area A6 (`sr-41`), Area A8 (`sr-52` + `sr-26`), Area A10 (`sr-59`), Area A11 (`sr-63`)
    # Use `sr-63`'s `model.py`? Wait: check if `sr-41` or `sr-63` `model.py` has `_A6_MLP` + `_cuda_graph_engine`!
    _extract_git_file(repo, "origin/sr-41/kernel-a6-packed-mlp:sr-41/a6_packed_mlp/sr41_mlp_packed.py", os.path.join(tmp_dir, "sr41_mlp_packed.py"))
    _extract_git_file(repo, "origin/sr-26/kernel-a8-elem:sr-26/kernel-a8-abc-v3-prod/sr52_muon_ns.py", os.path.join(tmp_dir, "sr52_muon_ns.py"))
    _extract_git_file(repo, "origin/sr-26/kernel-a8-elem:sr-26/kernel-a8-abc-v3-prod/sr26_optim_elem.py", os.path.join(tmp_dir, "sr26_optim_elem.py"))
    _extract_git_file(repo, "origin/sr-59/a10-12b-ckpt-policy:sr-59/a10_prod/inkling_ckpt.py", os.path.join(tmp_dir, "inkling_ckpt.py"))
    _extract_git_file(repo, "origin/sr-59/a10-12b-ckpt-policy:sr-59/a10_prod/sr43_sac_ckpt.py", os.path.join(tmp_dir, "sr43_sac_ckpt.py"))
    _extract_git_file(repo, "origin/sr-63/kernel-a11-cudagraphs:sr-63/a11_abc_unified_prod/sr63_cuda_graphs.py", os.path.join(tmp_dir, "sr63_cuda_graphs.py"))
    _extract_git_file(repo, "origin/sr-63/kernel-a11-cudagraphs:sr-63/a11_abc_unified_prod/model.py", os.path.join(tmp_dir, "model.py"))


def _worker(rank: int, world: int, init_file: str, comp_dir: str, return_dict) -> None:
    os.environ["OTINK_A9_ATTN_FIRST_MIN_MB"] = "0.0"  # Force `Attention-First` (`b2->b1->b0_L0/b0_rest->head`) even on small test shape!
    sys.path.insert(0, comp_dir)
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=world)
    try:
        import inkling_ckpt as IC
        import inkling_sconv
        import inkling_static_sconv
        import lexical as LEX
        import model as M
        import optim_zero1 as OZ
        import sr26_optim_elem as SR26
        import sr41_mlp_packed as A6
        import sr43_sac_ckpt as SAC
        import sr52_muon_ns as SR52
        import sr63_cuda_graphs as CG

        M.configure_kernel_set("gd_joint_opt", size="130m")
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        IC.patch(M)
        if hasattr(IC, "register_layer_fn"):
            IC.register_layer_fn("sac_mm", SAC.sac_mm_block)
            IC.register_layer_fn("sac_post", SAC.sac_post_block)
            IC.register_layer_fn("mlp_only", SAC.mlp_only_block)

        # Attach Area A6 (`_A6_MLP` + `A6_MODE = 2`) onto `M`
        M._A6_MLP = A6
        M.A6_MODE = 2

        V = 264
        layers = 6
        T = 64
        B_micro = 2
        N_micro = B_micro * T
        cfg = dict(
            M.CONFIG,
            vocab=V,
            bos_id=1,
            eos_id=2,
            eot_id=3,
            layers=layers,
            hidden=64,
            inter=320,
            heads=4,
            kv_heads=2,
            head_dim=64,
            qk_l2_clip_threshold=16.0,
            seq_len=T,
            sliding_window_size=32,
            d_rel=16,
            rel_extent=32,
            sconv_kernel_size=4,
            loop_start=0,
            loop_end=layers,
            loop_num_passes=1,
            n_layers_per_attn_res_block=3,
            checkpoint_loop=True,
            full_attn_every=3,
            full_attn_offset=2,
            use_split_band=True,
            use_smear=True,
            indep_head=True,
            sublayer_scale=True,
            attn_out_scale_init=2.0,
            mlp_out_scale_init=0.5,
            emb_drop=0.0,
        )
        pieces = [b""] * 4 + [f" tok_{i % 37}_{i // 37}".encode("ascii") for i in range(V - 4)]
        s_rows = LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3))

        def _make_model_and_opt(enable_a9: bool, act_ckpt: bool):
            c_use = dict(cfg, checkpoint_loop=act_ckpt)
            torch.manual_seed(2026)
            mod = M.Inkling2Mini(c_use)
            mod.init_weights(seed=0)
            mod.surface_rows = s_rows.clone()
            mod.head_surface_rows = s_rows.clone()
            LEX.zero_non_owner_(mod.embed.weight.data, mod.surface_rows)
            LEX.zero_non_owner_(mod.lm_head.weight.data, mod.head_surface_rows)
            mod._ws_dirty = True
            # Attach exact `sr41_mlp_packed.py` (`@dc7dae45b`) `dict` `_a6_mlp_cache` + `_PTR_TO_PACKED`!
            I_dim, D_dim = c_use["inter"], c_use["hidden"]
            slab_gu = torch.zeros((layers, 2 * I_dim, D_dim), dtype=torch.float32)
            slab_wd = torch.zeros((layers, D_dim, I_dim), dtype=torch.float32)
            w_gu_views = [slab_gu[li] for li in range(layers)]
            wd_views = [slab_wd[li] for li in range(layers)]
            copy_dsts = []
            for li in range(layers):
                copy_dsts.extend([slab_gu[li, :I_dim], slab_gu[li, I_dim:], slab_wd[li]])
            mod._a6_mlp_cache = {
                "device": mod.layers[0].gate_proj.weight.device,
                "w_gu": w_gu_views,
                "wd": wd_views,
                "dsts": copy_dsts,
                "slab_gu": slab_gu,
                "slab_wd": slab_wd,
            }

            def _refresh_a6(m):
                c_d = getattr(m, "_a6_mlp_cache", None)
                if getattr(m, "_ws_dirty", False) and isinstance(c_d, dict):
                    srcs = []
                    for blk in m.layers:
                        srcs.extend([blk.gate_proj.weight.detach(), blk.up_proj.weight.detach(), blk.down_proj.weight.detach()])
                    torch._foreach_copy_(c_d["dsts"], srcs)
                    for li, blk in enumerate(m.layers):
                        wg, wu, wd_p = blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight
                        pk = (int(wg.data_ptr()), int(wu.data_ptr()), int(wd_p.data_ptr()), -1)
                        A6._PTR_TO_PACKED[pk] = (c_d["w_gu"][li], c_d["wd"][li], int(wg._version), int(wu._version), int(wd_p._version))
                        blk._a6_w_gu = c_d["w_gu"][li]
                        blk._a6_wd = c_d["wd"][li]
                    m._ws_dirty = False

            _refresh_a6(mod)
            A6.refresh_model_mlp_cache = _refresh_a6

            opt = OZ.ShardedInklingMuonH(
                mod,
                rank=rank,
                world=world,
                horizon_b2=True,
                mom_warm_steps=10,
                emb_wd=0.04,
                muon_wd=0.01,
                head_wd=0.01,
                head_row_eq=0.15,
                rs_layers_per_bucket=2,
                rs_overlap=enable_a9,
                ag_overlap=enable_a9,
                zero1_adam=enable_a9,
                dual_pg=enable_a9,
            )
            return mod, opt

        # ------------------------------------------------------------------
        # 1. Reference Stock vs Full Phase-2 (`A6 + A7 + A8 + A9(zero1_adam=True) + A10`)
        # ------------------------------------------------------------------
        if hasattr(IC, "set_policy_fn"):
            IC.set_policy_fn(lambda *_a: ("sac_mm", "sac_post", "direct", "mlp_only", "fused_split", "direct"))

        def _step_loop(mod, opt, use_cg: bool = False, poison_mode: str = "none"):
            cg_eng = None
            if use_cg:
                g0 = torch.Generator().manual_seed(9000)
                s_ids = torch.randint(4, V, (B_micro, T), generator=g0, dtype=torch.long)
                s_ids[0, 15] = cfg["eos_id"]
                s_cu, _ = M.doc_boundaries(s_ids, eos_id=cfg["eos_id"])
                cg_eng = CG.install_graphed_trunk(
                    M,
                    mod,
                    opt,
                    N_micro=N_micro,
                    eos_id=cfg["eos_id"],
                    sample_ids_1d=s_ids.reshape(-1),
                    sample_cu=s_cu,
                    _dryrun_cpu_capture=True,
                )
                # Verify Bug #1 fix: `Part C` (`zero1_adam=True`) `emb` and `non_2d` ARE mapped + `emb` in `seg[0].final_params`!
                assert id(mod.embed.weight) in cg_eng._param_grad_map, "emb missing from GraphedTrunkEngine._param_grad_map!"
                for p_n2d in opt.non_2d:
                    assert id(p_n2d) in cg_eng._param_grad_map, "non_2d param missing from GraphedTrunkEngine._param_grad_map!"
                assert any(p is mod.embed.weight for p in cg_eng.segments[0].final_params), (
                    "emb missing from segments[0].final_params (Part C _on_emb_grad_ready would never fire)!"
                )
                assert opt.adam_flat_buf is None, "Expected opt.adam_flat_buf is None on Part C (A8 sr26_optim_elem compat)!"

            ptrs_before = [p.data_ptr() for p in list(mod.parameters()) + [opt.head_act]]
            vers_before = [p._version for p in list(mod.parameters()) + [opt.head_act]]

            losses = []
            traces = []
            head_still_pending_in_seg = []
            l1_still_nan_at_l0_mlp = []

            for s in range(3):
                mod.train()  # Verify `model.train(True)` does NOT prematurely drain cross-step Part B AG overlap!
                opt.zero_grads()
                aux_buf = torch.zeros(19, dtype=torch.float32)
                gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32)
                gW_tmp = torch.empty((V, cfg["hidden"] // 2), dtype=torch.float32)
                head_works = []
                mtp_grad = torch.zeros(16, dtype=torch.float32)
                step_loss = 0.0

                for m_i in range(2):
                    g_gen = torch.Generator().manual_seed(41000 + s * 100 + rank * 10 + m_i)
                    ids = torch.randint(4, V, (B_micro, T), generator=g_gen, dtype=torch.long)
                    ids[0, 17] = cfg["eos_id"]
                    tgt = torch.roll(ids, -1, dims=1).reshape(-1)
                    cu, mx = M.doc_boundaries(ids, eos_id=cfg["eos_id"])

                    if m_i == 0 and s > 0 and poison_mode != "none":
                        opt._ag_engine.last_hook_trace.clear()
                        eng = opt._ag_engine
                        # Save true unpacked weights & poison live tensors + A6 cache with NaNs until exact wait fires!
                        saved_l0 = {
                            "g": mod.layers[0].gate_proj.weight.data.clone(),
                            "u": mod.layers[0].up_proj.weight.data.clone(),
                            "d": mod.layers[0].down_proj.weight.data.clone(),
                        }
                        saved_rest = [
                            (
                                blk.gate_proj.weight.data.clone(),
                                blk.up_proj.weight.data.clone(),
                                blk.down_proj.weight.data.clone(),
                            )
                            for blk in mod.layers[1:]
                        ]
                        saved_head_act = opt.head_act.clone()

                        mod.layers[0].gate_proj.weight.data.fill_(float("nan"))
                        mod.layers[0].up_proj.weight.data.fill_(float("nan"))
                        mod.layers[0].down_proj.weight.data.fill_(float("nan"))
                        for blk in mod.layers[1:]:
                            blk.gate_proj.weight.data.fill_(float("nan"))
                            blk.up_proj.weight.data.fill_(float("nan"))
                            blk.down_proj.weight.data.fill_(float("nan"))
                        mod._a6_mlp_cache["slab_gu"].fill_(float("nan"))
                        mod._a6_mlp_cache["slab_wd"].fill_(float("nan"))
                        opt.head_act.fill_(float("nan"))

                        orig_wb0 = eng.wait_b0
                        orig_wb0_l0 = eng.wait_b0_l0
                        orig_wb0_rest = eng.wait_b0_rest
                        orig_whead = eng.wait_head

                        def _restore_l0():
                            mod.layers[0].gate_proj.weight.data.copy_(saved_l0["g"])
                            mod.layers[0].up_proj.weight.data.copy_(saved_l0["u"])
                            mod.layers[0].down_proj.weight.data.copy_(saved_l0["d"])

                        def _restore_rest():
                            for blk, (g_t, u_t, d_t) in zip(mod.layers[1:], saved_rest):
                                blk.gate_proj.weight.data.copy_(g_t)
                                blk.up_proj.weight.data.copy_(u_t)
                                blk.down_proj.weight.data.copy_(d_t)

                        def _hook_wb0():
                            if eng._pending_b0:
                                _restore_l0()
                                _restore_rest()
                            orig_wb0()

                        def _hook_wb0_l0():
                            if eng._pending_b0_l0:
                                _restore_l0()
                                # At Layer-0 pre-MLP, Layer-1+ (`b0_rest`) MUST still be poisoned (overlapped)!
                                l1_still_nan_at_l0_mlp.append(bool(torch.isnan(mod.layers[1].gate_proj.weight.data).all().item()))
                            orig_wb0_l0()

                        def _hook_wb0_rest():
                            if eng._pending_b0_rest:
                                _restore_rest()
                            orig_wb0_rest()

                        def _hook_whead():
                            if eng._pending_head:
                                opt.head_act.copy_(saved_head_act)
                            orig_whead()

                        eng.wait_b0 = _hook_wb0
                        eng.wait_b0_l0 = _hook_wb0_l0
                        eng.wait_b0_rest = _hook_wb0_rest
                        eng.wait_head = _hook_whead

                    if use_cg:
                        # Record whether `head_act` is still overlapped (`NaN`) while `segments[0]` executes!
                        if m_i == 0 and s > 0 and poison_mode == "cg":
                            orig_s0 = cg_eng.segments[0].wrapped_fn

                            def _probe_s0(*a, **kw):
                                head_still_pending_in_seg.append(
                                    bool(opt._ag_engine._pending_head and torch.isnan(opt.head_act).any().item())
                                )
                                assert not torch.isnan(mod._a6_mlp_cache["slab_gu"]).any().item(), (
                                    "Area A6 MLP cache still had NaN inside GraphedTrunkEngine segments[0]!"
                                )
                                return orig_s0(*a, **kw)

                            cg_eng.segments[0].wrapped_fn = _probe_s0
                            try:
                                h = cg_eng.run_hidden(ids.reshape(-1), cu, mx)
                            finally:
                                cg_eng.segments[0].wrapped_fn = orig_s0
                        else:
                            h = cg_eng.run_hidden(ids.reshape(-1), cu, mx)
                    else:
                        if m_i == 0 and s > 0 and poison_mode == "attn_first":
                            A6.refresh_model_mlp_cache(mod)  # Simulate microbatch-0 prologue A6 refresh!
                        h = mod.hidden(ids.reshape(-1), cu, mx)

                    if m_i == 0 and s > 0 and poison_mode != "none":
                        eng.wait_b0 = orig_wb0
                        eng.wait_b0_l0 = orig_wb0_l0
                        eng.wait_b0_rest = orig_wb0_rest
                        eng.wait_head = orig_whead
                        assert not torch.isnan(mod._a6_mlp_cache["slab_gu"]).any().item(), "A6 cache left NaN after hidden()!"
                        wg0, wu0, wd0 = mod.layers[0].gate_proj.weight, mod.layers[0].up_proj.weight, mod.layers[0].down_proj.weight
                        pk0 = (int(wg0.data_ptr()), int(wu0.data_ptr()), int(wd0.data_ptr()), -1)
                        assert pk0 in A6._PTR_TO_PACKED and A6._PTR_TO_PACKED[pk0][2:] == (int(wg0._version), int(wu0._version), int(wd0._version)), (
                            "A6 _PTR_TO_PACKED[pk0] missing or stale version after hidden()!"
                        )
                        traces.append(list(opt._ag_engine.last_hook_trace))

                    assert not torch.isnan(h).any().item(), f"NaN in hidden output (mode={poison_mode}, step={s}, micro={m_i})"
                    assert not torch.isnan(opt.head_act).any().item(), f"NaN in head_act (mode={poison_mode}, step={s})"

                    h_req = h.detach().requires_grad_(True)
                    W_req = opt.head_act.detach().requires_grad_(True)
                    logits = h_req @ W_req.t()
                    loss_m = torch.nn.functional.cross_entropy(logits, tgt) / 2.0
                    step_loss += float(loss_m.item())
                    loss_m.backward()
                    gW_m = W_req.grad.clone()
                    LEX.scatter_surface_grad_(gW_m, mod.head_surface_rows, gW_tmp)
                    gW_acc[:V].add_(gW_m)

                    if m_i == 1:
                        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                        mtp_grad.fill_(float((rank + 1) * (s + 1)))
                        w_mtp = dist.all_reduce(mtp_grad, op=dist.ReduceOp.AVG, group=getattr(opt, "pg_ctrl", None), async_op=True)
                        opt.begin_backward_comm()
                    h.backward(h_req.grad)
                    aux_buf.add_(torch.arange(1, 20, dtype=torch.float32))

                w_mtp.wait()
                opt.step(
                    lr=0.015,
                    adam_lr=0.006,
                    gW_full_or_pad=gW_acc,
                    head_works_list=head_works,
                    mom_cd_frac=0.1 * s,
                    batch_mult=1.0,
                    fball_radius_scale=0.95,
                    aux_ar_buf=aux_buf,
                )
                losses.append(step_loss)

            opt._ag_engine.finish_all()
            ptrs_after = [p.data_ptr() for p in list(mod.parameters()) + [opt.head_act]]
            vers_after = [p._version for p in list(mod.parameters()) + [opt.head_act]]
            ptr_inv = (ptrs_before == ptrs_after)
            ver_bumped = all(va > vb for va, vb in zip(vers_after, vers_before))
            if cg_eng is not None:
                CG.uninstall_graphed_trunk(mod, opt)
            full_p = {k: v.float().detach().clone() for k, v in mod.named_parameters()}
            opt.close()
            return {
                "losses": losses,
                "params": full_p,
                "traces": traces,
                "ptr_inv": ptr_inv,
                "ver_bumped": ver_bumped,
                "head_still_pending_in_seg": head_still_pending_in_seg,
                "l1_still_nan_at_l0_mlp": l1_still_nan_at_l0_mlp,
            }

        # Arm 0: Pure Stock reference (`act_ckpt=True`)
        m_ref, o_ref = _make_model_and_opt(enable_a9=False, act_ckpt=True)
        res_ref = _step_loop(m_ref, o_ref, use_cg=False, poison_mode="none")

        # Install Area A8 (`sr52_muon_ns` v4 + `sr26_optim_elem` v3.1) into `optim_zero1`!
        SR52.install_into_optim_zero1(OZ)
        SR26.install_into_optim_zero1(OZ)

        # Arm 1: `A6 + A7 + A8 + A9 (zero1_adam=True) + A10 (sac_mm on L0)` + `NaN` Attention-First Poison!
        m_a10, o_a10 = _make_model_and_opt(enable_a9=True, act_ckpt=True)
        res_a10 = _step_loop(m_a10, o_a10, use_cg=False, poison_mode="attn_first")

        # Arm 2: Stock reference (`act_ckpt=False`) vs `A6 + A7 + A8 + A9 (zero1_adam=True) + A11 GraphedTrunkEngine` + `NaN` CG Poison!
        m_ref_cg, o_ref_cg = _make_model_and_opt(enable_a9=False, act_ckpt=False)
        res_ref_cg = _step_loop(m_ref_cg, o_ref_cg, use_cg=False, poison_mode="none")

        m_cg, o_cg = _make_model_and_opt(enable_a9=True, act_ckpt=False)
        res_cg = _step_loop(m_cg, o_cg, use_cg=True, poison_mode="cg")

        max_dl_a10 = max(abs(a - b) for a, b in zip(res_ref["losses"], res_a10["losses"]))
        max_dp_a10 = max(float((res_ref["params"][k] - res_a10["params"][k]).abs().max().item()) for k in res_ref["params"])

        max_dl_cg = max(abs(a - b) for a, b in zip(res_ref_cg["losses"], res_cg["losses"]))
        max_dp_cg = max(float((res_ref_cg["params"][k] - res_cg["params"][k]).abs().max().item()) for k in res_ref_cg["params"])

        assert max_dl_a10 <= 2e-6 and max_dp_a10 <= 2e-4, f"A6+A8+A9+A10 mismatch: dL={max_dl_a10}, dP={max_dp_a10}"
        assert max_dl_cg <= 2e-6 and max_dp_cg <= 2e-4, f"A6+A8+A9+A11(CG) mismatch: dL={max_dl_cg}, dP={max_dp_cg}"
        assert res_a10["ptr_inv"] and res_a10["ver_bumped"], f"A10 ptr/ver failed: {res_a10['ptr_inv']}, {res_a10['ver_bumped']}"
        assert res_cg["ptr_inv"] and res_cg["ver_bumped"], f"CG ptr/ver failed: {res_cg['ptr_inv']}, {res_cg['ver_bumped']}"
        assert res_a10["traces"] == [["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"]] * 2, (
            f"Unexpected A10 Attention-First hook trace: {res_a10['traces']}"
        )
        assert all(res_a10["l1_still_nan_at_l0_mlp"]), "b0_rest was waited too early before Layer-0 MLP!"
        assert res_cg["traces"] == [["cg_trunk_entry", "head_wait"]] * 2, (
            f"Unexpected CG hook trace: {res_cg['traces']}"
        )
        assert all(res_cg["head_still_pending_in_seg"]), "Head-Last was waited too early instead of overlapping CG run_hidden!"

        if rank == 0:
            return_dict["summary"] = {
                "a6_a7_a8_a9_a10": {
                    "max_dloss": max_dl_a10,
                    "max_dparam": max_dp_a10,
                    "traces": res_a10["traces"][0],
                    "l1_overlapped_during_l0_mlp": all(res_a10["l1_still_nan_at_l0_mlp"]),
                    "ptr_invariant": res_a10["ptr_inv"],
                    "version_bumped": res_a10["ver_bumped"],
                },
                "a6_a7_a8_a9_a11_cudagraphs_zero1adam": {
                    "max_dloss": max_dl_cg,
                    "max_dparam": max_dp_cg,
                    "traces": res_cg["traces"][0],
                    "head_last_overlapped_across_cg_trunk": all(res_cg["head_still_pending_in_seg"]),
                    "ptr_invariant": res_cg["ptr_inv"],
                    "version_bumped": res_cg["ver_bumped"],
                },
            }
    except Exception:
        traceback.print_exc()
        return_dict[f"err_{rank}"] = traceback.format_exc()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def main():
    with tempfile.TemporaryDirectory(prefix="a9_phase2_all_") as tmp_dir:
        _build_phase2_sandbox(tmp_dir)
        init_file = os.path.join(tmp_dir, "dist_init")
        ctx = mp.get_context("spawn")
        mgr = ctx.Manager()
        ret = mgr.dict()
        world = 4
        procs = []
        for r in range(world):
            p = ctx.Process(target=_worker, args=(r, world, init_file, tmp_dir, ret))
            p.start()
            procs.append(p)
        for p in procs:
            p.join(timeout=180)
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with {p.exitcode}: {dict(ret)}")
        for k, v in dict(ret).items():
            if k.startswith("err_"):
                raise RuntimeError(f"Worker error {k}:\n{v}")
        import json
        print("[PHASE-2 ALL-AREA VERIFICATION PASS]", json.dumps(dict(ret["summary"]), indent=2))


if __name__ == "__main__":
    main()
