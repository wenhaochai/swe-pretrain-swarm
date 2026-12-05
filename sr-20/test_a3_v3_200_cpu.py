"""Audit + 2-rank CPU warm-checkpoint & `sac_full` verification for `/workspace/a3_partabc_v3_200`."""
from __future__ import annotations

import ast
import datetime
import glob
import importlib.util
import os
import sys

SUB_DIR = "/workspace/a3_partabc_v3_200"


def static_audit() -> None:
    py_files = sorted(glob.glob(os.path.join(SUB_DIR, "*.py")))
    assert len(py_files) == 26, f"Expected 26 .py files, got {len(py_files)}"
    for fp in py_files:
        bn = os.path.basename(fp)
        with open(fp, "r", encoding="utf-8") as f:
            src = f.read()
        tree = ast.parse(src, filename=fp)
        assert "sys.modules[__name__]" not in src, f"sys.modules[__name__] in {bn}"
        assert "/data/dev" not in src, f"/data/dev in {bn}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Try) and node.finalbody:
                for fn_node in ast.walk(ast.Module(body=node.finalbody, type_ignores=[])):
                    if isinstance(fn_node, ast.Attribute) and isinstance(fn_node.value, ast.Name):
                        if fn_node.value.id == "dist" and fn_node.attr in (
                            "barrier",
                            "all_reduce",
                            "broadcast",
                            "broadcast_object_list",
                            "reduce_scatter_tensor",
                            "all_gather_into_tensor",
                        ):
                            raise AssertionError(f"dist.{fn_node.attr} inside finally: in {bn}:{fn_node.lineno}")

    # Verify zero env-var mutation & zero 'model' leak when path-importing model.py (as Judge does)
    env_before = dict(os.environ)
    cwd_prev = os.getcwd()
    try:
        os.chdir("/tmp")
        sys.path.insert(0, SUB_DIR)
        spec = importlib.util.spec_from_file_location(
            "nanotb_submission_model_audit", os.path.join(SUB_DIR, "model.py")
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert "model" not in sys.modules, "'model' leaked into sys.modules during path-import!"
        import a3_parity_200 as AP  # noqa: F401
        env_after = dict(os.environ)
        env_diff = {
            k: (env_before.get(k), env_after.get(k))
            for k in set(env_before) | set(env_after)
            if env_before.get(k) != env_after.get(k)
        }
        assert env_diff == {}, f"Unexpected ENV_DIFF on library import: {env_diff}"

        import inkling_attn_fused as F_attn
        cls = F_attn.InklingAttnFused
        assert (cls.GL_DQ128, cls.GL_DKV_A2, cls.GL_FWD_A2) == (False, False, False)
        F_attn.set_kernel_set("gd_a2")
        assert (cls.GL_DQ128, cls.GL_DKV_A2, cls.GL_FWD_A2) == (True, True, True)
        assert F_attn._GLDQ128 is not None, "_GLDQ128 failed to import!"
        assert len(F_attn._A2_EXTRA_CANDS["fwd"]) >= 1 and len(F_attn._A2_EXTRA_CANDS["dkv"]) >= 1
        F_attn.set_kernel_set("gd_joint_opt")
        assert (cls.GL_DQ128, cls.GL_DKV_A2, cls.GL_FWD_A2) == (False, False, False)
    finally:
        os.chdir(cwd_prev)
    print("STATIC_AND_IMPORT_AUDIT PASS")


def rank_worker(rank: int, world: int, master_port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ["LOCAL_RANK"] = str(rank)
    if SUB_DIR not in sys.path:
        sys.path.insert(0, SUB_DIR)

    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    import a3_parity_200 as AP
    import inkling_ckpt
    import inkling_sconv
    import inkling_static_sconv
    import model as M
    import optim_zero1 as OZ
    import sr43_sac_ckpt
    from train import ToolCallMTPAdapter

    dist.init_process_group("gloo", rank=rank, world_size=world, timeout=datetime.timedelta(minutes=2))
    device = torch.device("cpu")
    try:
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)
        sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=False)
        inkling_ckpt.set_kernel_set("gd_a2_a10", legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128"})
        inkling_ckpt.set_mode("sac_full")
        AP.set_a3_mode(far_inplace=True, partb_fused=True, enable_sr20=True, use_v2=True, use_v3=True)

        cfg = dict(
            M.CONFIG,
            vocab=256,
            hidden=64,
            inter=128,
            layers=6,
            heads=4,
            kv_heads=2,
            head_dim=32,
            seq_len=128,
            sliding_window=32,
            sconv_kernel_size=4,
            loop_start=1,
            loop_end=6,
            loop_num_passes=1,
            n_layers_per_attn_res_block=3,
            checkpoint_loop=True,
            full_attn_every=3,
            full_attn_offset=2,
            use_split_band=True,
            use_smear=True,
            indep_head=True,
            sublayer_scale=True,
            eos_token_id=2,
            eot_token_id=3,
        )

        def make_all():
            m = M.Inkling2Mini(cfg).to(device)
            m.init_weights(0)
            o = OZ.ShardedInklingMuonH(
                m, rank=rank, world=world, horizon_b2=True, mom_warm_steps=4, emb_wd=0.04, head_row_eq=0.15
            )
            mtp = ToolCallMTPAdapter(64, eps=1e-6).to(device)
            mtp.init_weights(0)
            mtp_o = torch.optim.AdamW(list(mtp.parameters()), lr=1e-3, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01)
            return m, o, mtp, mtp_o

        def one_step(m, o, mtp, mtp_o, step_idx: int) -> float:
            g = torch.Generator(device="cpu").manual_seed(9000 + step_idx * 17 + rank)
            ids_2d = torch.randint(4, 250, (1, 128), generator=g, dtype=torch.long)
            ids_2d[0, 63] = 2
            cu, mx = M.doc_boundaries(ids_2d, eos_id=2)
            ids_1d = ids_2d.reshape(-1)
            tgt_1d = torch.roll(ids_2d, -1, dims=1).reshape(-1)
            o.zero_grads()
            mtp_o.zero_grad(set_to_none=False)
            h = m.hidden(ids_1d, cu, mx)
            w_act = o.head_act.detach().float().requires_grad_(True)
            logits = F.linear(h.float(), w_act)
            loss_ce = F.cross_entropy(logits, tgt_1d)
            e1 = m.embed.weight.detach().index_select(0, tgt_1d[:16])
            z2 = mtp.head2(h[:16], e1)
            loss_mtp = F.cross_entropy(F.linear(z2.float(), o.head_act.detach().float()), tgt_1d[1:17])
            tot = loss_ce + 0.1 * loss_mtp
            tot.backward()
            g_head_full = w_act.grad.float()
            pad_rows = o.head_act_pad.shape[0] - g_head_full.shape[0]
            if pad_rows > 0:
                g_head_pad = F.pad(g_head_full, (0, 0, 0, pad_rows))
            else:
                g_head_pad = g_head_full
            hw = [dist.all_reduce(g_head_pad, op=dist.ReduceOp.AVG, async_op=True)]
            for p in mtp.parameters():
                if p.grad is not None:
                    dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
            o.step(0.01, 0.004, g_head_pad, hw, mom_cd_frac=0.0, batch_mult=1.0, fball_radius_scale=1.0)
            mtp_o.step()
            lv = loss_ce.detach().float().clone()
            dist.all_reduce(lv, op=dist.ReduceOp.AVG)
            return float(lv.item())

        m0, o0, mtp0, mtp_o0 = make_all()
        sr43_sac_ckpt.reset_sac_stats()
        for s in range(1, 3):
            one_step(m0, o0, mtp0, mtp_o0, s)
        assert sr43_sac_ckpt.SAC_STATS["sac_full_visits"] > 0, f"sac_full did not fire: {sr43_sac_ckpt.SAC_STATS}"

        warm_ckpt = AP._capture_warm_ckpt(m0, o0, mtp0, mtp_o0)

        # Arm 1 from warm_ckpt on fresh instances
        m1, o1, mtp1, mtp_o1 = make_all()
        diff1 = AP._restore_warm_ckpt(m1, o1, mtp1, mtp_o1, warm_ckpt)
        assert diff1 == 0.0, f"rank {rank} diff1={diff1}"
        losses_1 = [one_step(m1, o1, mtp1, mtp_o1, s) for s in (3, 4, 5)]

        # Arm 2 from warm_ckpt after mutating state, verifying zero tensor aliasing across restores
        m2, o2, mtp2, mtp_o2 = make_all()
        one_step(m2, o2, mtp2, mtp_o2, 99)
        diff2 = AP._restore_warm_ckpt(m2, o2, mtp2, mtp_o2, warm_ckpt)
        assert diff2 == 0.0, f"rank {rank} diff2={diff2}"
        losses_2 = [one_step(m2, o2, mtp2, mtp_o2, s) for s in (3, 4, 5)]

        max_loss_diff = max(abs(a - b) for a, b in zip(losses_1, losses_2))
        assert max_loss_diff == 0.0, f"rank {rank} warm restore loss mismatch: {losses_1} vs {losses_2} (diff={max_loss_diff})"
        if rank == 0:
            print(
                f"WARM_CKPT_AND_SAC_FULL_2RANK PASS sac_full_visits={sr43_sac_ckpt.SAC_STATS['sac_full_visits']} "
                f"losses={losses_1} max_loss_diff={max_loss_diff}"
            )

        # End-to-end 2-rank test of `AP.run_preclock_suite` (Part I + Part II `live_12b_warm40` + `lines(records)`)
        import types
        import numpy as np
        from train import InklingLoader, step_wsd_schedule, compute_aux_schedules

        orig_specs = dict(AP.LADDER_SPECS)
        AP.LADDER_SPECS.clear()
        for sn in ("130m", "300m", "520m", "1_2b"):
            AP.LADDER_SPECS[sn] = dict(
                layers=4, hidden=64, inter=128, heads=4, kv_heads=2, head_dim=32,
                batch=2, micro=1, act_ckpt=(1 if sn == "1_2b" else 0),
            )

        class _DummyTok:
            vocab_size = 256
            bos_id = 1
            eos_id = 2
            special_tokens = {"bos": 1, "eos": 2, "eot": 3}
            system_bodies = {}
            pb = [bytes([i % 128]) for i in range(256)]

            def token_to_id(self, s: str):
                return 3 if s == "<|eot_id|>" else None

        class _DummyStream:
            n = 32
            sessions = 4
            tokens = 32 * 64

            def window(self, idx: int):
                rng = np.random.default_rng(1000 + int(idx))
                ids = rng.integers(4, 250, size=(64,), dtype=np.int64)
                ids[31] = 2
                cats = rng.integers(0, 9, size=(64,), dtype=np.uint8)
                return ids, cats

        def _tiny_build_cfg(t_args, ctok):
            return dict(
                M.CONFIG,
                vocab=ctok.vocab_size,
                hidden=t_args.hidden,
                inter=t_args.inter,
                layers=t_args.layers,
                heads=t_args.heads,
                kv_heads=t_args.kv_heads,
                head_dim=t_args.head_dim,
                qk_l2_clip=16.0,
                seq_len=t_args.seq_len,
                sliding_window=32,
                sconv_kernel_size=4,
                loop_start=1,
                loop_end=t_args.layers,
                loop_num_passes=1,
                n_layers_per_attn_res_block=2,
                checkpoint_loop=bool(t_args.act_ckpt),
                full_attn_every=2,
                full_attn_offset=1,
                use_split_band=True,
                use_smear=True,
                indep_head=True,
                sublayer_scale=True,
                eos_token_id=2,
                eot_token_id=3,
            )

        base_args = types.SimpleNamespace(seq_len=64, compile=0, seed=0, lr_mult=0.90, mtp_cap=32, ce_chunk=64)
        phi_arr = np.full((256,), -1, dtype=np.int64)
        canon_lut = np.arange(256, dtype=np.int64)
        recs, ref_b, ref_m = AP.run_preclock_suite(
            steps=4,
            t_proc0=0.0,
            max_wall_s=9999999999.0,
            base_args=base_args,
            ctok=_DummyTok(),
            stream=_DummyStream(),
            phi_arr=phi_arr,
            canon_lut=canon_lut,
            rank=rank,
            world=world,
            device=device,
            build_model_config_fn=_tiny_build_cfg,
            loader_cls=InklingLoader,
            mtp_cls=ToolCallMTPAdapter,
            step_wsd_fn=step_wsd_schedule,
            aux_sched_fn=compute_aux_schedules,
        )
        AP.LADDER_SPECS.clear()
        AP.LADDER_SPECS.update(orig_specs)
        assert len(recs) == 3 + 4 + 4 + 4 + 4, f"Unexpected record count: {len(recs)}"
        live_recs = [r for r in recs if r.get("suite") == "live_12b_warm40"]
        assert len(live_recs) == 4, f"Expected 4 live_12b_warm40 records, got {len(live_recs)}"
        assert all(r["sd_l1_match"] is True for r in live_recs), f"sd_l1_match failed: {live_recs}"
        assert "vs_abba_live" in live_recs[1] and "vs_abba_live" in live_recs[2], f"Missing vs_abba_live: {live_recs}"
        assert live_recs[1]["vs_abba_live"]["base_rerun_dmax"] == 0.0, f"Expected 0.0 CPU warm rerun dmax: {live_recs[1]['vs_abba_live']}"
        out_lines = AP.lines(recs)
        assert sum(1 for ln in out_lines if ln.startswith("A3_200STEP ")) == 15
        assert sum(1 for ln in out_lines if ln.startswith("A3_LIVE12B_WARM40 ")) == 4
        assert __import__("inkling_attn_fused").KERNEL_SET == "gd_joint_opt"
        assert inkling_ckpt.MODE == "legacy_split"
        if rank == 0:
            print(f"RUN_PRECLOCK_SUITE_E2E PASS total_recs={len(recs)} sample_live={out_lines[-2]}")
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "--worker" not in sys.argv:
        static_audit()
        import socket
        import torch.multiprocessing as mp

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        mp.spawn(rank_worker, args=(2, port), nprocs=2, join=True)
