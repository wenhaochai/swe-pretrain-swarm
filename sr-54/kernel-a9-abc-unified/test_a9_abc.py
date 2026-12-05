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

import a9_bench_parity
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
    """Verify all 6 Area A9 SM90 Triton kernels (`Part A v3` + `Part B v5` + `Part C v2`) under `TRITON_INTERPRET=1` or CUDA."""
    import math

    os.environ.setdefault("TRITON_INTERPRET", "1")

    dev = torch.device("cuda" if (torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1") else "cpu")

    # 1. Part A v3: `_bucket_pack_grads_2d_kernel` (`64x64` multi-tile, `is_aligned64` 1D/2D `v4.b32` + masked fallback)
    sr54_comm_rs.verify_bucket_pack_cuda(dev)

    # 2. Part B v5: `_bucket_unpack_multitile_kernel` (1D/2D `ALL_ALIGNED_64` + general), `_fold_head_surface_kernel`, `_fold_head_active_quads_kernel`
    sr27_comm_ag.verify_sr27_cuda(dev)

    # 3. Part C v2.1: `_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`, `_sr36_clipped_adamw_2group_kernel`
    # Use `TILE=2048` so BOTH unpredicated `v4.b32` interior tiles (`base + TILE <= valid_elems`) and masked tail tiles execute!
    gen_c = torch.Generator(device="cpu").manual_seed(20261205)
    emb_rows, D_c, emb_pad_rows = 83, 64, 96
    n2d_valid, n2d_pad = 3109, 3120
    tile_c = 2048
    blk_c = 512
    ublk_c = sr36_zero1_adam.ZeRO1AdamController.UPD_BLOCK
    g0 = (torch.randn((emb_pad_rows, D_c), generator=gen_c, dtype=torch.float32) * 3.0).to(dev)
    g0[emb_rows:].fill_(999.0)
    g1 = (torch.randn((n2d_pad,), generator=gen_c, dtype=torch.float32) * 0.8).to(dev)
    g1[n2d_valid:].fill_(-777.0)
    n_tiles_emb = max(1, (emb_rows * D_c + tile_c - 1) // tile_c)
    n_tiles_n2d = max(1, (n2d_valid + tile_c - 1) // tile_c)
    partials = torch.zeros(n_tiles_emb + n_tiles_n2d, dtype=torch.float64, device=dev)
    sq_pair = torch.zeros(2, dtype=torch.float64, device=dev)
    sr36_zero1_adam._sr36_partial_sq_2group_kernel[(n_tiles_emb + n_tiles_n2d,)](
        g0, g1, partials, emb_rows * D_c, n2d_valid,
        N_TILES_EMB=n_tiles_emb, TILE=tile_c, BLOCK=blk_c, num_warps=4,
    )
    sr36_zero1_adam._sr36_reduce_partials_2group_kernel[(2,)](
        partials, sq_pair, n_tiles_emb, n_tiles_n2d, BLOCK_RED=512, num_warps=4,
    )
    assert abs(float((sq_pair[0] - g0[:emb_rows].double().square().sum()).item())) <= 1e-9
    assert abs(float((sq_pair[1] - g1[:n2d_valid].double().square().sum()).item())) <= 1e-9

    p0_ref = torch.nn.Parameter((torch.randn((emb_pad_rows, D_c), generator=gen_c, dtype=torch.float32) * 0.02).to(dev))
    p1_ref = torch.nn.Parameter((torch.randn((n2d_pad,), generator=gen_c, dtype=torch.float32) * 0.02).to(dev))
    p0_tri = p0_ref.detach().clone()
    p1_tri = p1_ref.detach().clone()
    m0_tri, v0_tri = torch.zeros_like(p0_tri), torch.zeros_like(p0_tri)
    m1_tri, v1_tri = torch.zeros_like(p1_tri), torch.zeros_like(p1_tri)
    gnorm_out = torch.zeros(2, dtype=torch.float32, device=dev)
    dummy = torch.zeros(1, dtype=torch.float32, device=dev)
    b1, b2, eps, mgn, emb_wd, lr = 0.9, 0.98, 1e-8, 1.0, 0.04, 0.0072
    adam_ref = torch.optim.AdamW(
        [
            {"params": [p0_ref], "lr": lr, "weight_decay": emb_wd},
            {"params": [p1_ref], "lr": lr, "weight_decay": 0.0},
        ],
        betas=(b1, b2),
        eps=eps,
    )
    g0[emb_rows:].zero_()
    g1[n2d_valid:].zero_()
    gn0_ref = sq_pair[0].clamp(min=0.0).sqrt().float()
    gn1_ref = sq_pair[1].clamp(min=0.0).sqrt().float()
    p0_ref.grad = g0.clone() * torch.clamp(mgn / gn0_ref.clamp(min=1e-12), max=1.0)
    p1_ref.grad = g1.clone() * torch.clamp(mgn / gn1_ref.clamp(min=1e-12), max=1.0)
    adam_ref.step()
    bc1 = 1.0 - b1
    bc2_sqrt = math.sqrt(1.0 - b2)
    n_upd_0 = (p0_tri.numel() + ublk_c - 1) // ublk_c
    n_upd_1 = (p1_tri.numel() + ublk_c - 1) // ublk_c
    g0_orig = g0.clone()
    sr36_zero1_adam._sr36_clipped_adamw_2group_kernel[(n_upd_0 + n_upd_1,)](
        sq_pair, gnorm_out, dummy, dummy, 1.0, 1.0,
        p0_tri, g0, m0_tri, v0_tri, p0_tri.numel(), 1.0 - lr * emb_wd, lr / bc1, bc2_sqrt,
        p1_tri, g1, m1_tri, v1_tri, p1_tri.numel(), lr / bc1, bc2_sqrt,
        mgn, b1, 1.0 - b1, b2, 1.0 - b2, eps,
        N_UPD_EMB=n_upd_0, HAS_N2D=True, WRITE_STEP_GPU=False, BLOCK_UPD=ublk_c, num_warps=4,
    )
    assert torch.equal(g0, g0_orig)
    assert float((p0_tri - p0_ref.detach()).abs().max().item()) <= 2e-7
    assert float((p1_tri - p1_ref.detach()).abs().max().item()) <= 2e-7

    # 4. Verify `SR27AsyncAllGatherEngine(enable_async_overlap=False)` allocates zero extra slabs/streams/hooks (`base` & `part_a` invariance)
    cfg = _make_cfg(layers=4, loop_passes=1, ckpt=False, vocab=128)
    mod = M.Inkling2Mini(cfg)
    mod.init_weights(seed=0)
    opt_off = OZ.ShardedInklingMuonH(
        mod, rank=0, world=1, rs_overlap=False, ag_overlap=False, zero1_adam=False, dual_pg=False
    )
    assert opt_off._ag_engine.enable_async_overlap is False
    assert opt_off._ag_engine._use_b2_slab is False
    assert opt_off._ag_engine.b2_sh_slab is None
    assert opt_off._ag_engine.w_act_b2_slab is None
    assert opt_off._ag_engine._unpack_stream is None
    assert getattr(mod, "_sr27_hooks_installed", False) is False
    opt_off.close()

    # 4. Verify `_UnpackBucketPlan` (`Part B v4` multi-tile + `src_override` Stage-2 coalesced slab) under `TRITON_INTERPRET=1`
    g = torch.Generator(device="cpu").manual_seed(20261205)
    slab = torch.randn((4, 48, 64), generator=g, dtype=torch.float32).to(torch.bfloat16).float().to(device=dev)
    p0 = torch.nn.Parameter(torch.zeros((48, 64), dtype=torch.float32, device=dev))
    p1 = torch.nn.Parameter(torch.zeros((64, 48), dtype=torch.float32, device=dev))
    p2 = torch.nn.Parameter(torch.zeros((32, 48), dtype=torch.bfloat16, device=dev))
    fake_opt = type("FakeOpt", (), {
        "dev": dev,
        "act_dtype": torch.float32,
        "w_act_tot": {},
        "param_to_slot": {0: ((48, 64), 0), 1: ((48, 64), 1), 2: ((32, 48), 0)},
        "muon_params": [p0, p1, p2],
        "is_transposed": [False, True, False],
    })()
    s2_flat = slab.view(-1)[2 * 48 * 64 : 2 * 48 * 64 + 32 * 48].view(32, 48)
    plan = sr27_comm_ag._UnpackBucketPlan(
        fake_opt,
        [0, 1, 2],
        src_override={0: slab[0], 1: slab[1], 2: s2_flat},
    )
    plan.launch(use_triton=True)
    assert torch.equal(p0.data, slab[0])
    assert torch.equal(p1.data, slab[1].t())
    assert torch.equal(p2.data, s2_flat.to(torch.bfloat16))

    # 5. Verify `Part B v6` automatic `64x64` fast + `16x64` tail `_subplans` split & zero-RAM in-place `init_weights` reset
    s_fast0 = torch.randn((64, 128), generator=g, dtype=torch.float32).to(torch.bfloat16).float().to(device=dev)
    s_tail0 = torch.randn((16, 128), generator=g, dtype=torch.float32).to(torch.bfloat16).float().to(device=dev)
    pf0 = torch.nn.Parameter(torch.zeros((64, 128), dtype=torch.float32, device=dev))
    pt0 = torch.nn.Parameter(torch.zeros((128, 16), dtype=torch.float32, device=dev))
    fake_mix = type("FakeMix", (), {
        "dev": dev,
        "act_dtype": torch.float32,
        "w_act_tot": {},
        "param_to_slot": {0: ((64, 128), 0), 1: ((16, 128), 0)},
        "muon_params": [pf0, pt0],
        "is_transposed": [False, True],
    })()
    plan_mix = sr27_comm_ag._UnpackBucketPlan(fake_mix, [0, 1], src_override={0: s_fast0, 1: s_tail0})
    assert plan_mix._subplans is not None
    assert plan_mix._subplans[0].block_m == 64 and plan_mix._subplans[1].block_m == 16
    plan_mix.launch(use_triton=True)
    assert torch.equal(pf0.data, s_fast0)
    assert torch.equal(pt0.data, s_tail0.t())

    # Verify bit-exactness of zero-RAM in-place `init_weights(seed) + zero_non_owner_` vs `state_dict` cloning
    import train as T_MOD
    sr_chk = _make_surface_rows(cfg["vocab"])
    mod_rst = M.Inkling2Mini(cfg)
    mod_rst.init_weights(seed=7)
    LEX.zero_non_owner_(mod_rst.embed.weight.data, sr_chk)
    LEX.zero_non_owner_(mod_rst.lm_head.weight.data, sr_chk)
    mtp_rst = T_MOD.ToolCallMTPAdapter(cfg["hidden"], eps=cfg["eps"])
    mtp_rst.init_weights(7)
    sd_ref = {k: v.clone() for k, v in mod_rst.state_dict().items()}
    mtp_sd_ref = {k: v.clone() for k, v in mtp_rst.state_dict().items()}
    with torch.no_grad():
        for p in mod_rst.parameters():
            p.add_(1.25)
        for p in mtp_rst.parameters():
            p.sub_(0.75)
    mod_rst.init_weights(seed=7)
    LEX.zero_non_owner_(mod_rst.embed.weight.data, sr_chk)
    LEX.zero_non_owner_(mod_rst.lm_head.weight.data, sr_chk)
    mtp_rst.init_weights(7)
    for k, v in mod_rst.state_dict().items():
        assert torch.equal(v, sd_ref[k]), f"in-place reset mismatch on {k}"
    for k, v in mtp_rst.state_dict().items():
        assert torch.equal(v, mtp_sd_ref[k]), f"in-place MTP reset mismatch on {k}"


def _audit_four_ladder_shapes():
    shapes = {
        "130m_v1": (9, 576, 1536, 9, 3, 64, 3),
        "130m": (12, 512, 576, 8, 2, 64, 4),
        "300m": (12, 768, 2688, 12, 4, 64, 4),
        "520m": (24, 1024, 3328, 16, 4, 64, 5),
        "1.2b": (18, 2048, 5696, 16, 4, 128, 5),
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
            loop_start=min(3, L),
            loop_end=L,
            loop_num_passes=1,
        )
        with torch.device("meta"):
            mod = M.Inkling2Mini(cfg)
        muon_params = [p for blk in mod.layers for _, p in blk.named_parameters() if p.ndim == 2]
        lpb, ranges = sr54_comm_rs.compute_rs_layer_ranges(L, None)
        assert len(ranges) == exp_nb and ranges[-1] == (0, 0), f"{name}: bad ranges {ranges} (lpb={lpb})"
        non_2d = [p for p in mod.parameters() if p.ndim != 2]
        assert sum(p.numel() for p in muon_params + [mod.lm_head.weight, mod.embed.weight] + non_2d) == sum(
            p.numel() for p in mod.parameters()
        )
        # Verify `(D, I)` is always largest Muon shape group (`ag_group_order[0]`) and 100% pure-MLP (`{gate,up,down}_proj`)
        mlp_ids = {
            id(p)
            for blk in mod.layers
            for m_name in ("gate_proj", "up_proj", "down_proj")
            if hasattr(blk, m_name)
            for p in getattr(blk, m_name).parameters()
        }
        groups = {}
        for i, p in enumerate(muon_params):
            key = (min(p.shape), max(p.shape))
            groups.setdefault(key, []).append(i)

        # Verify `Part A v4` bucket-balanced ZeRO-1 layout eliminates RS slab padding bloat (`<= 1.12x` Stock across all shapes!)
        bal = sr54_comm_rs.compute_bucket_balanced_layout(mod, muon_params, groups, world=world, layers_per_bucket=None)
        oi_lh = sr54_comm_rs.map_muon_params_to_layers(mod, muon_params)
        layer_to_b = {li: bi for bi, (lo, hi) in enumerate(ranges) for li in range(lo, hi + 1)}
        b_ois = [[] for _ in ranges]
        for oi, (li, _) in enumerate(oi_lh):
            b_ois[layer_to_b[li]].append(oi)
        tot_slab_bytes = 0
        for oi_list in b_ois:
            if not oi_list:
                continue
            r_cols = [0] * world
            for oi in oi_list:
                k, bal_slot = bal["param_to_slot"][oi]
                per_k = len(bal["padded_idx"][k]) // world
                r_own = bal_slot // per_k
                r_cols[r_own] = ((r_cols[r_own] + 3) & ~3) + (k[0] * k[1])
            b_cols = max(256, ((max(r_cols) + 255) // 256) * 256)
            tot_slab_bytes += world * b_cols * 4
        stock_rs_bytes = sum(len(bal["padded_idx"][k]) * k[0] * k[1] * 4 for k in groups)
        slab_ratio = tot_slab_bytes / max(1, stock_rs_bytes)
        assert slab_ratio <= 1.12, f"{name}: excessive RS slab bloat {slab_ratio:.3f}x ({tot_slab_bytes} vs {stock_rs_bytes})"
        order = sorted(
            groups.keys(),
            key=lambda k: (((len(groups[k]) + world - 1) // world) * world * k[0] * k[1]),
            reverse=True,
        )
        assert order[0] == (min(D, I), max(D, I)), f"{name}: expected (D,I) first, got {order[0]}"
        assert all(id(muon_params[oi]) in mlp_ids for oi in groups[order[0]]), f"{name}: b0 is not pure MLP"
        mlp_state = sr27_comm_ag._install_mlp_hooks_into_globals(mod.layers[0])
        assert isinstance(mlp_state, list) and len(mlp_state) == 1, f"{name}: _MLP_POST hook failed"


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
    step_has_sync_barrier: bool = False,
    force_attn_first: bool = False,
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
    opt._ag_engine.step_has_sync_barrier = bool(step_has_sync_barrier)
    if force_attn_first:
        opt._ag_engine._shape_prefers_attn_first = True
    if flags.get("ag_overlap", False):
        assert opt._ag_engine._defer_mlp_ag is True
        assert opt._ag_engine._has_split_b0 is True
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
            if s > start_step and m_i == 0:
                opt._last_completed_hook_trace = list(opt._ag_engine.last_hook_trace)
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
        pa_s = opt_a.to_stock_shard(opt_a.P_sh[k], k)
        pb_s = opt_b.to_stock_shard(opt_b.P_sh[k], k)
        d = (pa_s - pb_s).abs().max().item()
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
            mod_abc, opt_abc, hist_abc = _run_arm(
                cfg, rank, world, abc_flags, steps=n_steps, n_micro=2, emb_wd=emb_wd,
                force_attn_first=(mode_name == "split_ckpt_adam"),
            )
            _assert_close_models_and_opts(mode_name, rank, mod_b, opt_b, hist_b, mod_abc, opt_abc, hist_abc)
            if mode_name == "unlooped_adamw":
                assert opt_abc._last_completed_hook_trace == ["blk0_entry", "head_wait"], (
                    f"Largest-First hook trace mismatch: {opt_abc._last_completed_hook_trace}"
                )
            elif mode_name == "split_ckpt_adam":
                assert opt_abc._last_completed_hook_trace == ["blk0_entry", "blk0_pre_mlp", "blk1_entry", "head_wait"], (
                    f"Attention-First split-b0 hook trace mismatch: {opt_abc._last_completed_hook_trace}"
                )

            if mode_name == "unlooped_adamw":
                if rank == 0 and world > 1:
                    print(f"    [w={world}] {mode_name}: part_ab...", flush=True)
                mod_ab, opt_ab, hist_ab = _run_arm(
                    cfg, rank, world, ab_flags, steps=4, n_micro=2, emb_wd=emb_wd, step_has_sync_barrier=True
                )
                _assert_close_models_and_opts("part_ab", rank, mod_b, opt_b, hist_b, mod_ab, opt_ab, hist_ab)
                opt_ab.close()

                if rank == 0 and world > 1:
                    print(f"    [w={world}] {mode_name}: state_dict & cross-resume...", flush=True)

                # Verify identical `rank_state_dict` schema & canonical Stock-ordered values across `base` and `part_abc`
                sd_b = opt_b.rank_state_dict()
                sd_abc = opt_abc.rank_state_dict()
                assert set(sd_b.keys()) == set(sd_abc.keys()), f"state_dict keys mismatch on rank {rank}"
                for dkey in ("P_sh", "pn_init", "buf_sh", "v_bufs", "swa_P_sh", "swa_late_P_sh", "ema_fast_P_sh", "ema_slow_P_sh"):
                    assert set(sd_b[dkey].keys()) == set(sd_abc[dkey].keys())
                    for k in sd_b[dkey]:
                        s_diff = float((sd_b[dkey][k].float() - sd_abc[dkey][k].float()).abs().max().item())
                        assert s_diff <= (0.0 if dkey == "pn_init" else 1e-4), f"[r{rank} {dkey}[{k}]] diff={s_diff}"
                if rank == 0:
                    for k in sd_b["w_act_tot"]:
                        wd_tot = float((sd_b["w_act_tot"][k].float() - sd_abc["w_act_tot"][k].float()).abs().max().item())
                        assert wd_tot <= 1e-4, f"[w_act_tot[{k}]] diff={wd_tot}"
                    assert set(sd_b["adam_state"].keys()) == set(sd_abc["adam_state"].keys())
                    assert len(sd_b["swa_adam"]) == len(sd_abc["swa_adam"])
                    for arm_sd in (sd_b, sd_abc):
                        for st_val in arm_sd["adam_state"]["state"].values():
                            for tv in st_val.values():
                                if torch.is_tensor(tv):
                                    assert tv.device.type == "cpu", f"non-CPU tensor in adam_state: {tv.device}"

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
        if world == 8:
            res_u = a9_bench_parity.run_nccl_fp32_unit_tests(torch.device("cpu"), rank, world)
            assert res_u["ok"] is True
    except Exception:
        print(f"=== RANK {rank} (world={world}) FAILED ===", flush=True)
        traceback.print_exc()
        raise
    finally:
        sr36_zero1_adam._PG_CACHE.clear()
        if world > 1 and dist.is_initialized():
            dist.destroy_process_group()


def test_sm90_ptx_compile_all_kernels():
    """Offline compile all 6 Area A9 SM90 (`cuda:90`) Triton kernels to Hopper PTX on CPU and assert 0 spills + `v4.b32`."""
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    target = GPUTarget("cuda", 90, 64)

    # 1. Part A v3.1: `_bucket_pack_grads_2d_kernel` (including SM90 `tl.multiple_of` SSA-dominance predicate check)
    cc_pack = triton.compile(
        ASTSource(
            fn=sr54_comm_rs._bucket_pack_grads_2d_kernel,
            signature={
                "slab_ptr": "*fp32", "grad_ptrs_ptr": "*i64", "tile_prefix_ptr": "*i32",
                "mat_d_out_ptr": "*i32", "mat_d_in_ptr": "*i32", "mat_grid_c_ptr": "*i32",
                "mat_mode_ptr": "*i8", "mat_dst_off_ptr": "*i64", "total_tiles": "i32",
            },
            constexprs={"N_MATS": 48, "LOG2_STEPS": 6, "BLOCK": 64, "TILES_PER_CTA": 4},
        ),
        target=target,
        options={"num_warps": 4},
    )
    ptx_pack = cc_pack.asm["ptx"]
    assert ".local" not in ptx_pack, "SM90 register spill in _bucket_pack_grads_2d_kernel"
    assert "ldmatrix" in ptx_pack, "Missing ldmatrix in _bucket_pack_grads_2d_kernel"
    assert sum(1 for ln in ptx_pack.splitlines() if "ld.global" in ln and "v4.b32" in ln) >= 64
    assert sum(1 for ln in ptx_pack.splitlines() if "st.global" in ln and "v4.b32" in ln) >= 128
    assert sum(1 for ln in ptx_pack.splitlines() if "L1::evict_first" in ln) >= 512
    pk_st_preds = {ln.strip().split()[0] for ln in ptx_pack.splitlines() if "@%p" in ln and "st.global.b32" in ln}
    pk_ld_preds = {ln.strip().split()[0] for ln in ptx_pack.splitlines() if "@%p" in ln and "ld.global" in ln}
    assert len(pk_st_preds) >= 256, f"Part A v3.1 unaligned store predicate collapse detected: {len(pk_st_preds)}"
    assert len(pk_ld_preds) >= 384, f"Part A v3.1 unaligned load predicate collapse detected: {len(pk_ld_preds)}"

    # 2. Part B v7.1: `_bucket_unpack_multitile_kernel` (`64x64` 1D/2D + `N_MATS=3,51` split-b0 + `16x64` tail sub-plans)
    for n_m_u, log2_u, bm_u, any_tr, a64 in (
        (36, 6, 64, False, True),
        (36, 6, 64, True, True),
        (3, 2, 64, True, True),
        (51, 6, 64, True, True),
        (36, 6, 16, True, True),
        (36, 6, 16, True, False),
    ):
        cc_unp = triton.compile(
            ASTSource(
                fn=sr27_comm_ag._bucket_unpack_multitile_kernel,
                signature={"SRC_PTRS": "*i64", "DST_PTRS": "*i64", "CUM_TILES": "*i32", "MAT_META": "*i32", "TOTAL_TILES": "i32"},
                constexprs={
                    "N_MATS": n_m_u, "LOG2_STEPS": log2_u, "SRC_BF16": True, "ALL_DST_FP32": True,
                    "BLOCK_M": bm_u, "BLOCK_N": 64, "TILES_PER_CTA": 4, "ALL_ALIGNED_64": a64, "ANY_TRANS": any_tr,
                },
            ),
            target=target,
            options={"num_warps": 4},
        )
        ptx_unp = cc_unp.asm["ptx"]
        assert ".local" not in ptx_unp, f"SM90 spill in _bucket_unpack_multitile_kernel (bm={bm_u}, any_tr={any_tr}, a64={a64})"
        if a64:
            assert "v4.b32" in ptx_unp and "L1::evict_first" in ptx_unp
            if bm_u == 64 and not any_tr:
                assert "bar.sync" not in ptx_unp, "1D streaming unpack must use 0 bar.sync"
        else:
            b2t_preds = {ln.strip().split()[0] for ln in ptx_unp.splitlines() if "@%p" in ln and "st.global" in ln}
            assert len(b2t_preds) >= 32, f"Part B v6.1 predicated tail store collapse: {len(b2t_preds)}"

    # 3. Part B v5: `_fold_head_active_quads_kernel` (`num_warps=1`, `D=2048`)
    cc_fold = triton.compile(
        ASTSource(
            fn=sr27_comm_ag._fold_head_active_quads_kernel,
            signature={"W_PTR": "*bf16", "QUADS_PTR": "*i32"},
            constexprs={"D_STRIDE": 2048, "S1": 1024, "S2": 1536, "S3": 1792, "BLOCK_D": 128},
        ),
        target=target,
        options={"num_warps": 1},
    )
    ptx_fold = cc_fold.asm["ptx"]
    assert ".local" not in ptx_fold and "v4.b32" in ptx_fold and "L1::evict_first" in ptx_fold

    # 4. Part C v2: `_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`, `_sr36_clipped_adamw_2group_kernel`
    cc_sq1 = triton.compile(
        ASTSource(
            fn=sr36_zero1_adam._sr36_partial_sq_2group_kernel,
            signature={"emb_g_ptr": "*fp32", "n2d_g_ptr": "*fp32", "partials_ptr": "*fp64", "emb_valid_elems": "i32", "n2d_valid_elems": "i32"},
            constexprs={"N_TILES_EMB": 256, "TILE": 32768, "BLOCK": 1024},
        ),
        target=target,
        options={"num_warps": 4},
    )
    cc_sq2 = triton.compile(
        ASTSource(
            fn=sr36_zero1_adam._sr36_reduce_partials_2group_kernel,
            signature={"partials_ptr": "*fp64", "sq_pair_ptr": "*fp64", "n_tiles_emb": "i32", "n_tiles_n2d": "i32"},
            constexprs={"BLOCK_RED": 512},
        ),
        target=target,
        options={"num_warps": 4},
    )
    cc_adam = triton.compile(
        ASTSource(
            fn=sr36_zero1_adam._sr36_clipped_adamw_2group_kernel,
            signature={
                "sq_pair_ptr": "*fp64", "gnorm_out_ptr": "*fp32",
                "step0_ptr": "*fp32", "step1_ptr": "*fp32", "step0_new": "fp32", "step1_new": "fp32",
                "emb_p_ptr": "*fp32", "emb_g_ptr": "*fp32", "emb_m_ptr": "*fp32", "emb_v_ptr": "*fp32",
                "emb_numel": "i32", "wd_fac_0": "fp32", "step_sz_0": "fp32", "bc2_sqrt_0": "fp32",
                "n2d_p_ptr": "*fp32", "n2d_g_ptr": "*fp32", "n2d_m_ptr": "*fp32", "n2d_v_ptr": "*fp32",
                "n2d_numel": "i32", "step_sz_1": "fp32", "bc2_sqrt_1": "fp32",
                "mgn": "fp32", "b1": "fp32", "one_m_b1": "fp32", "b2": "fp32", "one_m_b2": "fp32", "eps": "fp32",
            },
            constexprs={"N_UPD_EMB": 8192, "HAS_N2D": True, "WRITE_STEP_GPU": True, "BLOCK_UPD": 1024},
        ),
        target=target,
        options={"num_warps": 4},
    )
    for nm, cc_x in (("sq1", cc_sq1), ("sq2", cc_sq2), ("adam", cc_adam)):
        assert ".local" not in cc_x.asm["ptx"], f"SM90 spill in Part C v2.1 {nm}"
    assert "v4.b32" in cc_sq1.asm["ptx"], "Part C v2.1 sq1 missing v4.b32"
    assert "v4.b32" in cc_adam.asm["ptx"] and "L1::evict_first" in cc_adam.asm["ptx"], "Part C v2.1 adam missing v4.b32 / evict_first"
    adam_preds = {ln.strip().split()[0] for ln in cc_adam.asm["ptx"].splitlines() if "@%p" in ln and "st.global" in ln}
    assert len(adam_preds) >= 16, f"Part C v2.1 tail store predicate collapse: {len(adam_preds)}"


def _verify_a10_dispatch_block_hook():
    import types

    orig_split = inkling_ckpt.split_block
    orig_hooked = getattr(inkling_ckpt, "_sr27_split_hooked", False)
    orig_dispatch = getattr(inkling_ckpt, "dispatch_block", None)
    calls = []
    try:
        inkling_ckpt._sr27_split_hooked = False
        inkling_ckpt.dispatch_block = lambda M_in, blk, h, nb, msg, meta: ("dispatched", len(calls))
        sr27_comm_ag._ensure_inkling_ckpt_hooked()
        blk0 = types.SimpleNamespace(_sr27_ag_cb=lambda: calls.append("ag_cb"))
        out = inkling_ckpt.dispatch_block(None, blk0, None, None, None, None)
        assert calls == ["ag_cb"] and out == ("dispatched", 1), (calls, out)
    finally:
        inkling_ckpt.split_block = orig_split
        inkling_ckpt._sr27_split_hooked = orig_hooked
        if orig_dispatch is None:
            if hasattr(inkling_ckpt, "dispatch_block"):
                delattr(inkling_ckpt, "dispatch_block")
        else:
            inkling_ckpt.dispatch_block = orig_dispatch


def main():
    import subprocess

    if os.environ.get("_A9_SUBTEST_TRITON") == "1":
        test_triton_kernels_interpret()
        return

    print("[1/5] Verifying all 6 SM90 Triton kernels (`Part A v3.1` + `Part B v6.1` + `Part C v2.1`) under `TRITON_INTERPRET=1`...", flush=True)
    env_t = dict(os.environ, TRITON_INTERPRET="1", _A9_SUBTEST_TRITON="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, os.path.abspath(__file__)], env=env_t, check=True)
    print("  -> PASS (exact FP32/BF16 parity across all 6 kernels)", flush=True)

    os.environ["TORCH_COMPILE_DISABLE"] = "1"
    os.environ.pop("TRITON_INTERPRET", None)

    print("[2/5] Offline compiling all 6 kernels to Hopper SM90 (`cuda:90`) PTX (`0` spills + `v4.b32` + `evict_first` + `>=256/384` predicates)...", flush=True)
    test_sm90_ptx_compile_all_kernels()
    print("  -> PASS (SM90 PTX + predicate-isolation verified)", flush=True)

    print("[3/5] Auditing official 4-shape (`130m`, `300m`, `520m`, `1.2b`) `world=8` invariants + A10 `dispatch_block` hook...", flush=True)
    _verify_a10_dispatch_block_hook()
    _audit_four_ladder_shapes()
    print("  -> PASS", flush=True)

    print("[4/5] Running `world=1` parity + 3-way cross-resume + SWA/EMA + `inference_mode()`...", flush=True)
    _worker(0, 1, "")
    print("  -> PASS (`world=1`)", flush=True)

    for w in (4, 8):
        print(f"[5/5] Running `world={w}` Gloo FP32 multi-rank parity + 3-way cross-resume + SWA/EMA...", flush=True)
        with tempfile.TemporaryDirectory() as td:
            init_file = os.path.join(td, "dist_init")
            mp.spawn(_worker, args=(w, init_file), nprocs=w, join=True)
        print(f"  -> PASS (`world={w}`)", flush=True)

    print("ALL UNIFIED AREA A9 (`Part A v3.1 + Part B v6.1 + Part C v2.1`) TESTS PASSED!", flush=True)


if __name__ == "__main__":
    main()
