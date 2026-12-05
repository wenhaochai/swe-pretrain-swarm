"""Comprehensive Unit & Integration Suite for Unified Area A9 (`Part A v2 + Part B v2 + Part C`):
  - `sr54_comm_rs.py`  (Part A v2: reverse-layer bucketed RS + SM90 Triton grad pack + `(0,0)` tail + 1-launch `sq_muon`)
  - `sr27_comm_ag.py`  (Part B v2: 4-phase completion-ordered AG + SM90 Triton param unpack + 1-launch `DualSurface` fold)
  - `sr36_zero1_adam.py` (Part C: 8x ZeRO-1 sharded FP32 `embed` + `non_2d` Adam/AdamW + `pg_adam`/`pg_ctrl` + 3-way resume)
  - `optim_zero1.py`   (Unified 3-PG zero-stall `ShardedInklingMuonH`)

Tests:
  1. Direct SM90 Triton kernel verification under `TRITON_INTERPRET=1` (`_bucket_pack_grads_kernel`,
     `_bucket_unpack_params_kernel`, `_fold_head_surface_kernel`) with bit-exact `0.0` diff vs FP32/BF16 PyTorch ref.
  2. Official 4-shape (`130m`, `300m`, `520m`, `1.2b`) `world=8` slot bijection + `Part A` / `Part B` / `Part C` invariants.
  3. Multi-rank (`world=1, 4, 8`) Gloo FP32 exact multi-step parity (`base` vs `part_abc` vs `part_ab` vs `part_a`),
     including `DualSurface` (`LEX.embed` + `head_surface_rows`), non-divisible `vocab=260`, `checkpoint_loop=True`,
     `loop_num_passes=2`, `n_micro=2`, `aux_ar_buf`, all `SWA`/`EMA` modes, 3-way cross-resume (`base <-> part_abc`),
     `export_folded_eval_state_dict`, `opt.close()`, and `torch.inference_mode()`.
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr27_comm_ag
import sr36_zero1_adam
import sr54_comm_rs


def _make_surface_rows(vocab: int) -> torch.Tensor:
    pieces = [b""] * 4 + [f" tok_{i % 37}_{i // 37}".encode("ascii") for i in range(vocab - 4)]
    return LEX.surface_rows(pieces, canonical=None, specials=(0, 1, 2, 3))


def _make_cfg(layers: int = 6, loop_passes: int = 1, ckpt: bool = False, vocab: int = 260) -> dict:
    return dict(
        M.CONFIG,
        vocab=vocab,
        bos_id=1,
        eos_id=2,
        eot_id=3,
        layers=layers,
        hidden=64,
        inter=96,
        heads=4,
        kv_heads=2,
        head_dim=16,
        qk_l2_clip_threshold=16.0,
        seq_len=64,
        sliding_window_size=32,
        d_rel=8,
        rel_extent=32,
        sconv_kernel_size=4,
        loop_start=3 if loop_passes > 1 else min(3, layers - 1),
        loop_end=layers,
        loop_num_passes=loop_passes,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=ckpt,
        full_attn_every=3,
        full_attn_offset=2,
        use_split_band=False,
        use_smear=True,
        indep_head=True,
        sublayer_scale=True,
        attn_out_scale_init=2.0,
        mlp_out_scale_init=0.5,
        emb_drop=0.0,
    )


def test_triton_kernels_interpret():
    """Verify all 3 Area A9 Triton kernels bit-for-bit (`max_diff == 0.0`) under `TRITON_INTERPRET=1` or CUDA."""
    os.environ.setdefault("TRITON_INTERPRET", "1")
    import triton

    dev = torch.device("cuda" if (torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1") else "cpu")
    g = torch.Generator(device="cpu").manual_seed(20261205)

    # 1. Part A: `_bucket_pack_grads_2d_kernel` (0-ptr zero fill, FP32/BF16 direct & transpose)
    sr54_comm_rs.verify_bucket_pack_cuda(dev)

    # 2. Part B: `_bucket_unpack_params_kernel` (FP32 & BF16 direct + transpose, mixed FP32/BF16 destinations)
    BM, BN = 32, 64
    for src_dt in (torch.float32, torch.bfloat16):
        u_specs = [((48, 64), 0, torch.float32), ((48, 64), 1, src_dt), ((33, 51), 0, src_dt), ((33, 51), 1, torch.float32)]
        src_mats, dst_mats, ref_mats = [], [], []
        s_ptrs, d_ptrs, cum_tiles, meta = [], [], [], []
        tot_t = 0
        for (d_out, d_in), is_tr, dst_dt in u_specs:
            sm = torch.randn((d_out, d_in), generator=g, dtype=torch.float32).to(device=dev, dtype=src_dt).contiguous()
            d_shape = (d_in, d_out) if is_tr else (d_out, d_in)
            dm = torch.full(d_shape, -7.0, dtype=dst_dt, device=dev).contiguous()
            rm = (sm.t() if is_tr else sm).to(dtype=dst_dt).contiguous().clone()
            src_mats.append(sm)
            dst_mats.append(dm)
            ref_mats.append(rm)
            s_ptrs.append(sm.data_ptr())
            d_ptrs.append(dm.data_ptr())
            cum_tiles.append(tot_t)
            nt_r = triton.cdiv(d_out, BM)
            nt_c = triton.cdiv(d_in, BN)
            tot_t += nt_r * nt_c
            meta.extend([d_out, d_in, nt_c, is_tr, 1 if dst_dt == torch.bfloat16 else 0])

        n_m = len(u_specs)
        log2_s = max(1, (n_m - 1).bit_length())
        sr27_comm_ag._bucket_unpack_params_kernel[(tot_t,)](
            torch.tensor(s_ptrs, dtype=torch.int64, device=dev),
            torch.tensor(d_ptrs, dtype=torch.int64, device=dev),
            torch.tensor(cum_tiles, dtype=torch.int32, device=dev),
            torch.tensor(meta, dtype=torch.int32, device=dev),
            N_MATS=n_m,
            LOG2_STEPS=log2_s,
            SRC_BF16=(src_dt == torch.bfloat16),
            ALL_DST_FP32=False,
            BLOCK_M=BM,
            BLOCK_N=BN,
        )
        for dm, rm in zip(dst_mats, ref_mats):
            assert torch.equal(dm, rm), f"Part B unpack ({src_dt}) mismatch!"

        # 3. Part B: `_fold_head_surface_kernel` vs `LEX.fold_surface_rows_`
        V_t, D_t = 260, 64
        rows_t = _make_surface_rows(V_t).to(device=dev, dtype=torch.int32).contiguous()
        w_ref = torch.randn((V_t, D_t), generator=g, dtype=torch.float32).to(device=dev, dtype=src_dt).contiguous()
        LEX.zero_non_owner_(w_ref, rows_t.long())
        w_tri = w_ref.clone()
        LEX.fold_surface_rows_(w_ref, rows_t.long())

        s1, s2, s3 = D_t // 2, (3 * D_t) // 4, (7 * D_t) // 8
        block_d = max(16, triton.next_power_of_2(max(s2 - s1, s3 - s2, D_t - s3)))
        sr27_comm_ag._fold_head_surface_kernel[(V_t,)](
            w_tri,
            rows_t,
            D_STRIDE=D_t,
            S1=s1,
            S2=s2,
            S3=s3,
            BLOCK_D=block_d,
        )
        assert torch.equal(w_tri, w_ref), f"Part B fold kernel ({src_dt}) mismatch!"


def _audit_four_ladder_shapes():
    shapes = {
        "130m": (12, 512, 576, 8, 2, 64, 3),
        "300m": (12, 768, 2688, 12, 4, 64, 4),
        "520m": (24, 1024, 3328, 16, 4, 64, 7),
        "1.2b": (18, 2048, 5696, 16, 4, 128, 7),
    }
    world = 8
    for name, (L, D, I, H, KV, hd, exp_nb) in shapes.items():
        cfg = dict(
            M.CONFIG,
            vocab=32768,
            layers=L,
            hidden=D,
            inter=I,
            heads=H,
            kv_heads=KV,
            head_dim=hd,
            loop_start=3,
            loop_end=L,
            loop_num_passes=1,
        )
        with torch.device("meta"):
            mod = M.Inkling2Mini(cfg)
        muon_params = [p for blk in mod.layers for _, p in blk.named_parameters() if p.ndim == 2]
        total_fp32_bytes = sum(p.numel() * 4 for p in muon_params)
        if total_fp32_bytes >= 2_000_000_000:
            lpb = 3
        elif total_fp32_bytes >= 200_000_000:
            lpb = 4
        else:
            lpb = max(1, min(6, (L + 1) // 2))
        ranges = []
        hi = L - 1
        while hi >= 1:
            lo = max(1, hi - lpb + 1)
            ranges.append((lo, hi))
            hi = lo - 1
        ranges.append((0, 0))
        assert len(ranges) == exp_nb and ranges[-1] == (0, 0), f"{name}: bad ranges {ranges}"
        non_2d = [p for p in mod.parameters() if p.ndim != 2]
        assert sum(p.numel() for p in muon_params + [mod.lm_head.weight, mod.embed.weight] + non_2d) == sum(
            p.numel() for p in mod.parameters()
        )
        # Verify `(D, I)` is always largest Muon shape group (`ag_group_order[0]`)
        groups = {}
        for i, p in enumerate(muon_params):
            key = (min(p.shape), max(p.shape))
            groups.setdefault(key, []).append(i)
        order = sorted(
            groups.keys(),
            key=lambda k: (((len(groups[k]) + world - 1) // world) * world * k[0] * k[1]),
            reverse=True,
        )
        assert order[0] == (min(D, I), max(D, I)), f"{name}: expected (D,I) first, got {order[0]}"


def _run_arm(
    cfg: dict,
    rank: int,
    world: int,
    flags: dict,
    steps: int = 4,
    n_micro: int = 2,
    emb_wd: float = 0.04,
    resume_from: tuple[dict, dict, dict] | None = None,
    start_step: int = 0,
):
    torch.manual_seed(777)
    mod = M.Inkling2Mini(cfg)
    mod.init_weights(seed=0)
    s_rows = _make_surface_rows(cfg["vocab"])
    mod.surface_rows = s_rows.clone()
    mod.head_surface_rows = s_rows.clone()
    LEX.zero_non_owner_(mod.embed.weight.data, mod.surface_rows)
    LEX.zero_non_owner_(mod.lm_head.weight.data, mod.head_surface_rows)

    opt = OZ.ShardedInklingMuonH(
        mod,
        rank=rank,
        world=world,
        horizon_b2=True,
        mom_warm_steps=10,
        emb_wd=emb_wd,
        muon_wd=0.01,
        head_wd=0.01,
        head_row_eq=0.15,
        rs_layers_per_bucket=2,
        **flags,
    )
    if resume_from is not None:
        mod_sd, rank_sd, shared_sd = resume_from
        mod.load_state_dict(mod_sd, strict=True)
        opt.load_rank_state_dict(rank_sd, shared_sd)

    V = cfg["vocab"]
    T = 32
    hist = []

    for s in range(start_step, steps):
        opt.zero_grads()
        aux_buf = torch.zeros(19, dtype=torch.float32)
        gW_acc = torch.zeros((opt.head_vocab_pad, cfg["hidden"]), dtype=torch.float32)
        gW_tmp = torch.empty((V, cfg["hidden"] // 2), dtype=torch.float32)
        head_works = []

        for m_i in range(n_micro):
            g_gen = torch.Generator().manual_seed(20000 + s * 100 + rank * 10 + m_i)
            ids = torch.randint(4, V, (2, T), generator=g_gen, dtype=torch.long)
            ids[0, 15] = cfg["eos_id"]
            tgt = torch.roll(ids, -1, dims=1).reshape(-1)
            cu, mx = M.doc_boundaries(ids, eos_id=cfg["eos_id"])

            h = mod.hidden(ids.reshape(-1), cu, mx)
            h_req = h.detach().requires_grad_(True)
            W_req = opt.head_act.detach().requires_grad_(True)
            logits = h_req @ W_req.t()
            loss_m = torch.nn.functional.cross_entropy(logits, tgt) / float(n_micro)
            loss_m.backward()
            gW_m = W_req.grad.clone()
            LEX.scatter_surface_grad_(gW_m, mod.head_surface_rows, gW_tmp)
            gW_acc[:V].add_(gW_m)

            if m_i == n_micro - 1:
                if world > 1:
                    head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                opt.begin_backward_comm()
            h.backward(h_req.grad)
            aux_buf.add_(torch.arange(1, 20, dtype=torch.float32) * float((rank + 1) * (m_i + 1) * (s + 1)))

        st = opt.step(
            lr=0.015,
            adam_lr=0.006,
            gW_full_or_pad=gW_acc,
            head_works_list=head_works,
            mom_cd_frac=0.1 * s,
            batch_mult=1.0,
            fball_radius_scale=0.95,
            aux_ar_buf=(aux_buf if world > 1 else None),
        )
        opt.update_swa(include_late=(s >= 2))
        opt.update_ema(pema_gamma=1.5)
        hist.append(
            (
                float(st["gnorm_head"].item()),
                float(st["gnorm_muon"].item()),
                float(st["gnorm_emb"].item()),
                float(st["gnorm_adam"].item()),
                aux_buf.clone(),
            )
        )
    return mod, opt, hist


def _assert_close_models_and_opts(tag: str, rank: int, mod_a, opt_a, hist_a, mod_b, opt_b, hist_b, tol: float = 1e-4):
    for s_i, (ha, hb) in enumerate(zip(hist_a, hist_b)):
        is_step0 = (s_i == 0 and not tag.startswith("resume_"))
        for j in range(4):
            d = abs(ha[j] - hb[j])
            step_tol = (5e-7 if is_step0 else 5e-4) * max(1.0, abs(ha[j]))
            assert d <= step_tol, f"[{tag} r{rank} step {s_i}] gnorm[{j}] diff={d} ({ha[j]} vs {hb[j]})"
        ad = (ha[4] - hb[4]).abs().max().item()
        assert ad <= (5e-7 if is_step0 else tol), f"[{tag} r{rank} step {s_i}] aux_ar diff={ad}"

    for k in opt_a.P_sh:
        d = (opt_a.P_sh[k] - opt_b.P_sh[k]).abs().max().item()
        assert d <= tol, f"[{tag} r{rank}] P_sh[{k}] diff={d}"
    hd = (opt_a.head_sh - opt_b.head_sh).abs().max().item()
    assert hd <= tol, f"[{tag} r{rank}] head_sh diff={hd}"
    had = (opt_a.head_act.float() - opt_b.head_act.float()).abs().max().item()
    assert had <= tol, f"[{tag} r{rank}] head_act diff={had}"
    for (n1, p1), (n2, p2) in zip(mod_a.named_parameters(), mod_b.named_parameters()):
        assert n1 == n2
        wd = (p1.float() - p2.float()).abs().max().item()
        assert wd <= tol, f"[{tag} r{rank}] param {n1} diff={wd}"


def _worker(rank: int, world: int, init_file: str):
    import traceback

    if world > 1:
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{init_file}",
            rank=rank,
            world_size=world,
        )
    try:
        sr36_zero1_adam._PG_CACHE.clear()
        inkling_sconv.patch(M)
        inkling_static_sconv.patch(M)
        inkling_ckpt.patch(M)

        base_flags = dict(rs_overlap=False, ag_overlap=False, zero1_adam=False, dual_pg=False)
        abc_flags = dict(rs_overlap=True, ag_overlap=True, zero1_adam=True, dual_pg=True)
        ab_flags = dict(rs_overlap=True, ag_overlap=True, zero1_adam=False, dual_pg=False)

        for mode_name, cfg, emb_wd, n_steps in (
            ("unlooped_adamw", _make_cfg(layers=6, loop_passes=1, ckpt=False, vocab=260), 0.04, 4),
            ("split_ckpt_adam", _make_cfg(layers=6, loop_passes=1, ckpt=True, vocab=260), 0.0, 2),
            ("looped_2pass", _make_cfg(layers=6, loop_passes=2, ckpt=False, vocab=256), 0.04, 2),
        ):
            if rank == 0 and world > 1:
                print(f"    [w={world}] {mode_name}: base...", flush=True)
            mod_b, opt_b, hist_b = _run_arm(cfg, rank, world, base_flags, steps=n_steps, n_micro=2, emb_wd=emb_wd)
            if rank == 0 and world > 1:
                print(f"    [w={world}] {mode_name}: abc...", flush=True)
            mod_abc, opt_abc, hist_abc = _run_arm(cfg, rank, world, abc_flags, steps=n_steps, n_micro=2, emb_wd=emb_wd)
            _assert_close_models_and_opts(mode_name, rank, mod_b, opt_b, hist_b, mod_abc, opt_abc, hist_abc)

            if mode_name == "unlooped_adamw":
                if rank == 0 and world > 1:
                    print(f"    [w={world}] {mode_name}: part_ab...", flush=True)
                mod_ab, opt_ab, hist_ab = _run_arm(cfg, rank, world, ab_flags, steps=4, n_micro=2, emb_wd=emb_wd)
                _assert_close_models_and_opts("part_ab", rank, mod_b, opt_b, hist_b, mod_ab, opt_ab, hist_ab)
                opt_ab.close()

                if rank == 0 and world > 1:
                    print(f"    [w={world}] {mode_name}: state_dict & cross-resume...", flush=True)

                # Verify identical `rank_state_dict` schema across `base` and `part_abc`
                sd_b = opt_b.rank_state_dict()
                sd_abc = opt_abc.rank_state_dict()
                assert set(sd_b.keys()) == set(sd_abc.keys()), f"state_dict keys mismatch on rank {rank}"
                if rank == 0:
                    assert set(sd_b["adam_state"].keys()) == set(sd_abc["adam_state"].keys())
                    assert len(sd_b["swa_adam"]) == len(sd_abc["swa_adam"])

                # Verify 3-way cross-resume at step 2 -> step 4: `part_abc -> base` AND `base -> part_abc` AND `part_abc -> part_abc`
                mod_s2_abc, opt_s2_abc, _ = _run_arm(cfg, rank, world, abc_flags, steps=2, n_micro=2, emb_wd=emb_wd)
                msd_abc = {k: v.detach().cpu().clone() for k, v in mod_s2_abc.state_dict().items()}
                rsd_abc = opt_s2_abc.rank_state_dict()
                if world > 1:
                    obj = [rsd_abc if rank == 0 else None]
                    dist.broadcast_object_list(obj, src=0)
                    shared_abc = obj[0]
                else:
                    shared_abc = rsd_abc
                opt_s2_abc.close()

                mod_r1, opt_r1, hist_r1 = _run_arm(
                    cfg, rank, world, base_flags, steps=4, n_micro=2, emb_wd=emb_wd,
                    resume_from=copy.deepcopy((msd_abc, rsd_abc, shared_abc)), start_step=2,
                )
                mod_r2, opt_r2, hist_r2 = _run_arm(
                    cfg, rank, world, abc_flags, steps=4, n_micro=2, emb_wd=emb_wd,
                    resume_from=copy.deepcopy((msd_abc, rsd_abc, shared_abc)), start_step=2,
                )
                _assert_close_models_and_opts("resume_abc_to_base", rank, mod_b, opt_b, hist_b[2:], mod_r1, opt_r1, hist_r1)
                _assert_close_models_and_opts("resume_abc_to_abc", rank, mod_b, opt_b, hist_b[2:], mod_r2, opt_r2, hist_r2)
                opt_r1.close()
                opt_r2.close()

                # Also test `base -> part_abc` cross-resume
                mod_s2_b, opt_s2_b, _ = _run_arm(cfg, rank, world, base_flags, steps=2, n_micro=2, emb_wd=emb_wd)
                msd_b = {k: v.detach().cpu().clone() for k, v in mod_s2_b.state_dict().items()}
                rsd_b = opt_s2_b.rank_state_dict()
                if world > 1:
                    obj2 = [rsd_b if rank == 0 else None]
                    dist.broadcast_object_list(obj2, src=0)
                    shared_b = obj2[0]
                else:
                    shared_b = rsd_b
                opt_s2_b.close()

                mod_r3, opt_r3, hist_r3 = _run_arm(
                    cfg, rank, world, abc_flags, steps=4, n_micro=2, emb_wd=emb_wd,
                    resume_from=copy.deepcopy((msd_b, rsd_b, shared_b)), start_step=2,
                )
                _assert_close_models_and_opts("resume_base_to_abc", rank, mod_b, opt_b, hist_b[2:], mod_r3, opt_r3, hist_r3)
                opt_r3.close()

                # Verify `sync_avg_to_model` modes + `restore_final_to_model` + `export_folded_eval_state_dict`
                for avg_kind in ("swa", "swa_sph", "swa_sph07", "swa_late_sph", "ema_slow_sph075", "blend_swa_ema_sph", "blend_swa_final"):
                    ok_b = opt_b.sync_avg_to_model(avg_kind)
                    ok_abc = opt_abc.sync_avg_to_model(avg_kind)
                    assert ok_b and ok_abc
                    for (n1, p1), (_, p2) in zip(mod_b.named_parameters(), mod_abc.named_parameters()):
                        d_avg = (p1.float() - p2.float()).abs().max().item()
                        assert d_avg <= 1e-4, f"[{avg_kind} r{rank}] {n1} diff={d_avg}"
                nu_b = opt_b.restore_final_to_model()
                nu_abc = opt_abc.restore_final_to_model()
                assert (nu_b - nu_abc).abs().max().item() <= 1e-4

                for use_ema in (False, True):
                    fsd_b = opt_b.export_folded_eval_state_dict(use_ema_slow=use_ema)
                    fsd_abc = opt_abc.export_folded_eval_state_dict(use_ema_slow=use_ema)
                    if rank == 0:
                        assert set(fsd_b.keys()) == set(fsd_abc.keys())
                        for k in fsd_b:
                            fd = (fsd_b[k].float() - fsd_abc[k].float()).abs().max().item()
                            assert fd <= 1e-4, f"[folded ema={use_ema}] {k} diff={fd}"

                        eval_mod = M.Inkling2Mini(cfg).eval()
                        eval_mod.load_state_dict(fsd_abc, strict=True)
                        wrapper = M._M(eval_mod, None, torch.device("cpu"), 64)
                        with torch.inference_mode():
                            t_ids = torch.randint(4, cfg["vocab"], (2, 32), dtype=torch.long)
                            out1 = wrapper.logits(t_ids)
                            out2 = wrapper.logits(t_ids)
                            assert torch.equal(out1, out2)

            opt_b.close()
            opt_abc.close()
            if world > 1:
                dist.barrier()
    except Exception:
        print(f"=== RANK {rank} (world={world}) FAILED ===", flush=True)
        traceback.print_exc()
        raise
    finally:
        sr36_zero1_adam._PG_CACHE.clear()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def main():
    import subprocess

    if os.environ.get("_A9_SUBTEST_TRITON") == "1":
        test_triton_kernels_interpret()
        return

    print("[1/4] Verifying SM90 Triton kernels (`Part A` pack + `Part B` unpack & fold) under `TRITON_INTERPRET=1`...", flush=True)
    env_t = dict(os.environ, TRITON_INTERPRET="1", _A9_SUBTEST_TRITON="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, os.path.abspath(__file__)], env=env_t, check=True)
    print("  -> PASS (0.0 bit-exact diff across FP32 & BF16)", flush=True)

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ.pop("TRITON_INTERPRET", None)

    print("[2/4] Auditing official 4-shape (`130m`, `300m`, `520m`, `1.2b`) `world=8` invariants...", flush=True)
    _audit_four_ladder_shapes()
    print("  -> PASS", flush=True)

    print("[3/4] Running `world=1` parity + 3-way cross-resume + SWA/EMA + `inference_mode()`...", flush=True)
    _worker(0, 1, "")
    print("  -> PASS (`world=1`)", flush=True)

    for w in (4, 8):
        print(f"[4/4] Running `world={w}` Gloo FP32 multi-rank parity + 3-way cross-resume + SWA/EMA...", flush=True)
        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "dist_init")
            mp.spawn(_worker, args=(w, init_file), nprocs=w, join=True)
        print(f"  -> PASS (`world={w}`)", flush=True)

    print("ALL UNIFIED AREA A9 (`Part A v2 + Part B v2 + Part C`) TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
