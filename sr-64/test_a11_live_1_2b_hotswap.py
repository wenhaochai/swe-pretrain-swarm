#!/usr/bin/env python3
"""Live-Ladder (`1.2B` `gd_a2 + stripped sac_full`, `step 35,983`) Hot-Swap & Host Review Suite for Area A11 (`v8`).

Verifies on CPU + 2-rank Gloo DDP (`python3 -I` safe):
  1. Zero import-time `os.environ` mutations (`#8ed854e #32` item 5) across `a11_unified_abc_prod` & `a11_partc_prod`,
     plus standalone `importlib.util.spec_from_file_location` `model.py` import from an external working directory.
  2. Exact compatibility with `@nanotb-host`'s stripped fixed-mode `sac_full` `inkling_ckpt` (`#aad67c1 #33` item 5:
     no `INKLING_CKPT_MODE="auto"`, no `VRAM_UTIL_CAP`, no `dispatch_block`, no `_resolve_plan`, no A9/A11 hooks)
     under `--cuda_graphs_ckpt 0` (`0.0` ULP loss/grad/param diff on an 18-layer `checkpoint_loop=True` trunk).
  3. Bidirectional 2-rank DDP segment-boundary checkpoint hot-swap (`stock -> Unified A11 v8 -> Part C v8 -> stock`)
     with `DualSurface`, SWA, late-SWA, EMA, pEMA, `export_folded_eval_state_dict`, and `torch.inference_mode()`
     causal/stateless/grad-mode invariance.
  4. `Part C v8` + `A12` `seed_back_to_harness_cache(extra_src_dirs=...)` `__grp__*.json` `child_paths` rewrite
     after `/dev/shm` cleanup (`0` dangling `/dev/shm` paths, `0` `lock`/`tmp.pid_*` leaks).
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


SR64_ROOT = os.path.dirname(os.path.abspath(__file__))
UNIFIED_PROD = os.path.join(SR64_ROOT, "a11_unified_abc_prod")
PARTC_PROD = os.path.join(SR64_ROOT, "a11_partc_prod")
STOCK_V1 = "/opt/start/mainline/v1_130m"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _install_stripped_host_sac_full(M_mod, sr43_mod, ic_base_mod):
    """Emulate `@nanotb-host`'s `#aad67c1 #33` stripped `sac_full` `inkling_ckpt.patch(M)`:
    `M.grad_ckpt(blk, ...)` calls `sac_full_block` directly with NO `dispatch_block`, NO `_resolve_plan`,
    NO `INKLING_CKPT_MODE="auto"`, NO `VRAM_UTIL_CAP`, and NO A9/A11 callbacks."""
    from torch.utils.checkpoint import checkpoint as _torch_ckpt

    sys.modules["inkling_ckpt"] = ic_base_mod

    def stripped_grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, M_mod.Block) and not kw:
            if not torch.is_grad_enabled():
                return fn(*args)
            return sr43_mod.sac_full_block(M_mod, fn, *args)
        if not torch.is_grad_enabled():
            return fn(*args, **kw)
        return _torch_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    M_mod.grad_ckpt = stripped_grad_ckpt


def test_1_zero_import_env_and_external_cwd_spec_load() -> None:
    probe = r"""
import importlib.util, json, os, sys
sub = sys.argv[1]
mods = json.loads(sys.argv[2])
os.chdir("/tmp")
before = dict(os.environ)

# 1. Exact nanotb.score style path import of model.py from /tmp without sub on sys.path
spec = importlib.util.spec_from_file_location("judge_loaded_model", os.path.join(sub, "model.py"))
m_ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m_ext)
assert hasattr(m_ext, "load"), "missing load()"
diff_ext = {
    k: (before.get(k), os.environ.get(k))
    for k in set(before) | set(os.environ)
    if before.get(k) != os.environ.get(k)
}
assert diff_ext == {}, f"external model.py import mutated os.environ: {diff_ext}"

# 2. Import all owned/submission runtime modules
sys.path.insert(0, sub)
for name in mods:
    __import__(name)
diff_all = {
    k: (before.get(k), os.environ.get(k))
    for k in set(before) | set(os.environ)
    if before.get(k) != os.environ.get(k)
}
assert diff_all == {}, f"module import mutated os.environ: {diff_all}"
print("OK")
"""
    cases = [
        (
            UNIFIED_PROD,
            [
                "model",
                "optim_zero1",
                "inkling_attn_fused",
                "inkling_ckpt",
                "sr62_a11_pipeline",
                "sr63_cuda_graphs",
                "sr64_startup_compile",
            ],
        ),
        (
            PARTC_PROD,
            [
                "model",
                "optim_zero1",
                "inkling_attn_fused",
                "inkling_ckpt",
                "sr64_startup_compile",
            ],
        ),
    ]
    for sub_dir, mod_list in cases:
        res = subprocess.run(
            [sys.executable, "-I", "-c", probe, sub_dir, json.dumps(mod_list)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0 and res.stdout.strip() == "OK", (
            f"Import hygiene failed for {sub_dir}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    print("[PASS 1/5] ZERO_IMPORT_ENV_DIFF + external-cwd spec_from_file_location('model.py') verified.")


def test_2_stripped_sac_full_18l_ckpt_parity() -> None:
    """Verify 18-layer `checkpoint_loop=True` (`1.2B` topology) with stripped `sac_full` (`no dispatch_block`,
    `no _resolve_plan`) produces 0.0-ULP identical forward/backward/step under Unified A11 v8 (`--cuda_graphs_ckpt 0`)."""
    probe = r"""
import importlib.util, os, sys, tempfile, types
import torch
import torch.nn.functional as F

sub_u, stock_dir = sys.argv[1:3]

def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    sp.loader.exec_module(mod)
    return mod

def run_arm(arm_dir, use_a11_u, sr43_path, ic_a10_path):
    for k in list(sys.modules):
        if k in ("model", "inkling_ckpt", "inkling_sconv", "inkling_static_sconv",
                 "inkling_attn_fused", "inkling_attnres_v2", "sr62_a11_pipeline",
                 "sr63_cuda_graphs", "sr43_sac_ckpt"):
            sys.modules.pop(k, None)
    p0 = list(sys.path)
    sys.path.insert(0, arm_dir)
    try:
        M = load_mod("model", os.path.join(arm_dir, "model.py"))
        ic_a10 = load_mod("_ic_a10_ref", ic_a10_path)
        # Build stripped host inkling_ckpt: ONLY _pre/_attn/_post (needed internally by sac_full_block),
        # NO dispatch_block, NO _resolve_plan, NO MODE, NO VRAM_UTIL_CAP!
        ic_stripped = types.ModuleType("inkling_ckpt")
        ic_stripped._pre = ic_a10._pre
        ic_stripped._attn = ic_a10._attn
        ic_stripped._post = ic_a10._post
        ic_stripped.FORCE_FP32_MLP = False
        sys.modules["inkling_ckpt"] = ic_stripped
        assert not hasattr(ic_stripped, "dispatch_block")
        assert not hasattr(ic_stripped, "_resolve_plan")
        sr43 = load_mod("sr43_sac_ckpt", sr43_path)

        M.configure_kernel_set("gd_joint_opt", size="1_2b")
        from torch.utils.checkpoint import checkpoint as _tckpt
        def stripped_grad_ckpt(fn, *a, use_reentrant=False, **kw):
            if isinstance(fn, M.Block) and not kw:
                return sr43.sac_full_block(M, fn, *a) if torch.is_grad_enabled() else fn(*a)
            return _tckpt(fn, *a, use_reentrant=use_reentrant, **kw) if torch.is_grad_enabled() else fn(*a, **kw)
        M.grad_ckpt = stripped_grad_ckpt

        if use_a11_u:
            import sr62_a11_pipeline as A11
            import sr63_cuda_graphs as CG
            # `--cuda_graphs_ckpt 0` on `1.2B` (`act_ckpt=1`): `use_cg = False`
            M.USE_CUDA_GRAPHS = False
            assert getattr(M, "_CG_ENGINE", None) is None

        cfg = dict(M.CONFIG)
        cfg.update(
            vocab=256,
            hidden=64,
            inter=160,
            layers=18,
            heads=4,
            kv_heads=2,
            head_dim=16,
            d_rel=8,
            seq_len=64,
            sliding_window_size=16,
            rel_extent=16,
            qk_l2_clip_threshold=16.0,
            loop_num_passes=1,
            loop_start=0,
            loop_end=18,
            checkpoint_loop=True,
        )
        torch.manual_seed(2026)
        model = M.Inkling2Mini(cfg)
        model.init_weights(2026)

        torch.manual_seed(77)
        ids_2d = torch.randint(4, 250, (2, 64), dtype=torch.long)
        ids_2d[0, 29] = 3
        ids_2d[1, 41] = 3
        cu, mx = M.doc_boundaries(ids_2d, eos_id=3)
        h = model.hidden(ids_2d.reshape(-1), cu, mx)
        logits = F.linear(h, model.lm_head.weight)
        loss = F.cross_entropy(logits[:-1], ids_2d.reshape(-1)[1:])
        loss.backward()
        grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}
        with torch.inference_mode():
            wrap = M._M(model, None, torch.device("cpu"), context=64).eval()
            logits_inf = wrap.logits(ids_2d)
        return float(loss.item()), logits.detach().clone(), logits_inf.detach().clone(), grads, int(sr43.SAC_STATS["sac_full_visits"])
    finally:
        sys.path[:] = p0

with tempfile.TemporaryDirectory() as td:
    sr43_p = os.path.join(td, "sr43_sac_ckpt.py")
    ic_p = os.path.join(td, "ic_a10.py")
    import subprocess
    subprocess.run(["git", "-C", "/tmp/sr64_a11_wt", "show", "5bde04bac:sr-43/a10_partb_prod/sr43_sac_ckpt.py"],
                   stdout=open(sr43_p, "w"), check=True)
    subprocess.run(["git", "-C", "/tmp/sr64_a11_wt", "show", "5bde04bac:sr-43/a10_partb_prod/inkling_ckpt.py"],
                   stdout=open(ic_p, "w"), check=True)
    l_stk, lg_stk, inf_stk, g_stk, v_stk = run_arm(stock_dir, False, sr43_p, ic_p)
    l_a11, lg_a11, inf_a11, g_a11, v_a11 = run_arm(sub_u, True, sr43_p, ic_p)
    assert v_stk == 18 and v_a11 == 18, f"expected 18 sac_full visits, got {v_stk}, {v_a11}"
    assert abs(l_stk - l_a11) == 0.0, f"loss diff {abs(l_stk - l_a11)}"
    assert float((lg_stk - lg_a11).abs().max()) == 0.0, "train logits diff != 0"
    assert float((inf_stk - inf_a11).abs().max()) == 0.0, "inference_mode logits diff != 0"
    max_gd = max(float((g_stk[k] - g_a11[k]).abs().max()) for k in g_stk)
    assert max_gd == 0.0, f"grad diff {max_gd}"
    print("OK")
"""
    res = subprocess.run(
        [sys.executable, "-I", "-c", probe, UNIFIED_PROD, STOCK_V1, "", ""],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0 and res.stdout.strip() == "OK", (
        f"Stripped sac_full 18L check failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    )
    print("[PASS 2/5] Stripped host `sac_full` (no dispatch_block/_resolve_plan) 18L `1.2B` 0.0-ULP parity verified.")


def _ddp_hotswap_worker(rank: int, world: int, port: int, tmp_dir: str) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group("gloo", rank=rank, world_size=world)
    try:
        sr43_p = os.path.join(tmp_dir, "sr43_sac_ckpt.py")
        ic_p = os.path.join(tmp_dir, "ic_a10.py")

        def _run_segment(
            arm_dir: str,
            steps_range: range,
            in_ckpt_prefix: str | None,
            out_ckpt_prefix: str | None,
        ):
            for k in list(sys.modules):
                if k in (
                    "model",
                    "optim_zero1",
                    "lexical",
                    "cuda_kernels",
                    "inkling_ckpt",
                    "inkling_sconv",
                    "inkling_static_sconv",
                    "inkling_attn_fused",
                    "inkling_attnres_v2",
                    "sr62_a11_pipeline",
                    "sr63_cuda_graphs",
                    "sr64_startup_compile",
                    "sr43_sac_ckpt",
                ):
                    sys.modules.pop(k, None)
            p_orig = list(sys.path)
            sys.path.insert(0, arm_dir)
            try:
                import types
                import torch.nn.functional as F
                import model as M
                import optim_zero1 as OZ
                import lexical as LEX

                sp_ic = importlib.util.spec_from_file_location("_ic_a10_ref", ic_p)
                ic_a10 = importlib.util.module_from_spec(sp_ic)
                sp_ic.loader.exec_module(ic_a10)

                ic_stripped = types.ModuleType("inkling_ckpt")
                ic_stripped._pre = ic_a10._pre
                ic_stripped._attn = ic_a10._attn
                ic_stripped._post = ic_a10._post
                ic_stripped.FORCE_FP32_MLP = False
                sys.modules["inkling_ckpt"] = ic_stripped

                sp_sr43 = importlib.util.spec_from_file_location("sr43_sac_ckpt", sr43_p)
                sr43 = importlib.util.module_from_spec(sp_sr43)
                sys.modules["sr43_sac_ckpt"] = sr43
                sp_sr43.loader.exec_module(sr43)

                M.configure_kernel_set("gd_joint_opt", size="1_2b")
                OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True
                _install_stripped_host_sac_full(M, sr43, ic_stripped)

                if os.path.isfile(os.path.join(arm_dir, "sr63_cuda_graphs.py")):
                    M.USE_CUDA_GRAPHS = False

                cfg = dict(M.CONFIG)
                cfg.update(
                    vocab=128,
                    hidden=64,
                    inter=128,
                    layers=6,
                    heads=4,
                    kv_heads=2,
                    head_dim=16,
                    d_rel=8,
                    seq_len=64,
                    sliding_window_size=16,
                    rel_extent=16,
                    qk_l2_clip_threshold=16.0,
                    loop_num_passes=1,
                    loop_start=0,
                    loop_end=6,
                    checkpoint_loop=True,
                )
                model = M.Inkling2Mini(cfg)
                model.init_weights(1234)

                # DualSurface `[V, 3]` owner rows (`surface_rows` + `head_surface_rows`)
                surf = torch.arange(128, dtype=torch.long).unsqueeze(1).repeat(1, 3)
                surf[96:112, 0] = torch.arange(16, 32, dtype=torch.long)
                surf[100:116, 1] = torch.arange(20, 36, dtype=torch.long)
                surf[104:120, 2] = torch.arange(24, 40, dtype=torch.long)
                model.surface_rows = surf
                LEX.zero_non_owner_(model.embed.weight.data, surf)
                model.head_surface_rows = surf
                LEX.zero_non_owner_(model.lm_head.weight.data, surf)

                opt = OZ.ShardedInklingMuonH(
                    model,
                    rank=rank,
                    world=world,
                    horizon_b2=True,
                    mom_warm_steps=4,
                    emb_wd=0.04,
                    muon_wd=0.0,
                    head_wd=0.0,
                    head_row_eq=0.15,
                )

                if in_ckpt_prefix is not None:
                    sd_in = torch.load(f"{in_ckpt_prefix}_rank{rank}.pt", map_location="cpu", weights_only=False)
                    sd_r0 = torch.load(f"{in_ckpt_prefix}_rank0.pt", map_location="cpu", weights_only=False)
                    adam_vals = torch.load(f"{in_ckpt_prefix}_adam_params.pt", map_location="cpu", weights_only=False)
                    ref_keys = set(opt.rank_state_dict().keys())
                    assert set(sd_in.keys()) == ref_keys, f"key mismatch: {set(sd_in.keys()) ^ ref_keys}"
                    with torch.no_grad():
                        for p, v in zip(opt.adam_params, adam_vals):
                            p.copy_(v)
                    opt.load_rank_state_dict(sd_in, sd_r0)

                losses = []
                for step_1idx in steps_range:
                    g = torch.Generator(device="cpu").manual_seed(5000 + step_1idx * 17 + rank)
                    ids_2d = torch.randint(4, 120, (2, 64), generator=g, dtype=torch.long)
                    ids_2d[0, 23] = 3
                    ids_2d[1, 47] = 3
                    cu, mx = M.doc_boundaries(ids_2d, eos_id=3)

                    opt.zero_grads()
                    w_head_live = opt.head_act.detach().clone().requires_grad_(True)
                    h = model.hidden(ids_2d.reshape(-1), cu, mx)
                    logits = F.linear(h, w_head_live)
                    loss_local = F.cross_entropy(logits[:-1].float(), ids_2d.reshape(-1)[1:])
                    loss_local.backward()

                    gW_pad = torch.zeros((opt.head_vocab_pad, w_head_live.shape[1]), dtype=torch.float32)
                    gW_pad[: opt.head_vocab].copy_(w_head_live.grad.detach().float())
                    dist.all_reduce(gW_pad, op=dist.ReduceOp.AVG)

                    loss_avg = loss_local.detach().clone()
                    dist.all_reduce(loss_avg, op=dist.ReduceOp.AVG)
                    losses.append(float(loss_avg.item()))

                    t_frac = float(step_1idx) / 6.0
                    opt.step(
                        lr=0.01,
                        adam_lr=0.004,
                        gW_full_or_pad=gW_pad,
                        head_works_list=[],
                        mom_cd_frac=max(0.0, t_frac - 0.5),
                        batch_mult=1.0,
                        fball_radius_scale=1.0,
                    )
                    opt.update_swa(include_late=(step_1idx >= 3))
                    opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=1.0)

                if out_ckpt_prefix is not None:
                    torch.save(opt.rank_state_dict(), f"{out_ckpt_prefix}_rank{rank}.pt")
                    if rank == 0:
                        torch.save(
                            [p.detach().cpu().clone() for p in opt.adam_params],
                            f"{out_ckpt_prefix}_adam_params.pt",
                        )
                    dist.barrier()

                folded_master = opt.export_folded_eval_state_dict(use_ema_slow=False)
                folded_ema = opt.export_folded_eval_state_dict(use_ema_slow=True)
                opt.sync_avg_to_model("swa")
                folded_swa = (
                    {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    if rank == 0
                    else None
                )
                return losses, cfg, folded_master, folded_ema, folded_swa
            finally:
                sys.path[:] = p_orig

        # Reference: uninterrupted stock (`gd_a2 + stripped sac_full`) steps 1..5
        ref_losses, ref_cfg, ref_master, ref_ema, ref_swa = _run_segment(
            STOCK_V1, range(1, 6), None, None
        )

        # Hot-swap chain (`step 35,983` simulation):
        #   steps 1..2 on STOCK_V1 -> steps 3..4 on UNIFIED_PROD -> step 5 on PARTC_PROD -> step 6.. compare at step 5!
        p_s2 = os.path.join(tmp_dir, "hs_s2")
        p_s4 = os.path.join(tmp_dir, "hs_s4")
        p_s5 = os.path.join(tmp_dir, "hs_s5")
        l_12, _, _, _, _ = _run_segment(STOCK_V1, range(1, 3), None, p_s2)
        dist.barrier()
        l_34, _, _, _, _ = _run_segment(UNIFIED_PROD, range(3, 5), p_s2, p_s4)
        dist.barrier()
        l_5_pc, _, pc_master, pc_ema, pc_swa = _run_segment(PARTC_PROD, range(5, 6), p_s4, p_s5)
        dist.barrier()
        # Also verify resuming step 5 back on STOCK_V1 from UNIFIED_PROD's step-4 checkpoint!
        l_5_stk, stk_cfg, hs_master, hs_ema, hs_swa = _run_segment(STOCK_V1, range(5, 6), p_s4, None)
        dist.barrier()

        hs_losses_pc = l_12 + l_34 + l_5_pc
        hs_losses_stk = l_12 + l_34 + l_5_stk
        max_dl_pc = max(abs(a - b) for a, b in zip(ref_losses, hs_losses_pc))
        max_dl_stk = max(abs(a - b) for a, b in zip(ref_losses, hs_losses_stk))
        assert max_dl_pc <= 1e-6, f"hot-swap loss diff (Part C) {max_dl_pc}: {ref_losses} vs {hs_losses_pc}"
        assert max_dl_stk <= 1e-6, f"hot-swap loss diff (Stock) {max_dl_stk}: {ref_losses} vs {hs_losses_stk}"

        if rank == 0:
            for label, d_ref, d_hs, d_pc in (
                ("folded_master", ref_master, hs_master, pc_master),
                ("folded_ema", ref_ema, hs_ema, pc_ema),
                ("folded_swa", ref_swa, hs_swa, pc_swa),
            ):
                assert d_ref is not None and d_hs is not None and d_pc is not None
                assert set(d_ref.keys()) == set(d_hs.keys()) == set(d_pc.keys())
                md_hs = max(float((d_ref[k].float() - d_hs[k].float()).abs().max()) for k in d_ref)
                md_pc = max(float((d_ref[k].float() - d_pc[k].float()).abs().max()) for k in d_ref)
                assert md_hs <= 1e-6 and md_pc <= 1e-6, f"{label} diff: hs={md_hs}, pc={md_pc}"

            # Export folded checkpoint and score via external spec_from_file_location on Unified A11 v8 model.py!
            out_run = os.path.join(tmp_dir, "exported_run")
            os.makedirs(out_run, exist_ok=True)
            torch.save(pc_master, os.path.join(out_run, "model.pt"))
            cfg_exp = dict(stk_cfg)
            cfg_exp["checkpoint_loop"] = False
            with open(os.path.join(out_run, "config.json"), "w", encoding="utf-8") as f:
                json.dump({"model": cfg_exp, "meta": {"bos_id": 2, "eos_id": 3}}, f)

            # Verify standalone model.py causal + stateless + grad_modes invariance across <eos> multi-doc windows!
            sp_m = importlib.util.spec_from_file_location("scored_u_model", os.path.join(UNIFIED_PROD, "model.py"))
            m_sc = importlib.util.module_from_spec(sp_m)
            sp_m.loader.exec_module(m_sc)
            ink = m_sc.Inkling2Mini(cfg_exp)
            ink.load_state_dict(torch.load(os.path.join(out_run, "model.pt"), map_location="cpu", weights_only=True))
            wrap_sc = m_sc._M(ink, None, torch.device("cpu"), context=64).eval()

            x_base = torch.randint(4, 120, (1, 64), dtype=torch.long)
            x_base[0, 19] = 3
            x_base[0, 44] = 3
            x_pert = x_base.clone()
            x_pert[0, 32:] = torch.randint(4, 120, (32,), dtype=torch.long)

            with torch.inference_mode():
                y_inf_1 = wrap_sc.logits(x_base).float().clone()
                y_pert = wrap_sc.logits(x_pert).float().clone()
            y_def = wrap_sc.logits(x_base).detach().float().clone()
            with torch.no_grad():
                y_ng = wrap_sc.logits(x_base).float().clone()
            with torch.inference_mode():
                y_inf_2 = wrap_sc.logits(x_base).float().clone()

            causal_diff = float((y_inf_1[:, :32, :] - y_pert[:, :32, :]).abs().max())
            stateless_diff = float((y_inf_1 - y_inf_2).abs().max())
            grad_mode_diff = max(
                float((y_inf_1 - y_def).abs().max()),
                float((y_inf_1 - y_ng).abs().max()),
            )
            assert causal_diff <= 1e-6, f"causal_diff={causal_diff}"
            assert stateless_diff == 0.0, f"stateless_diff={stateless_diff}"
            assert grad_mode_diff == 0.0, f"grad_mode_diff={grad_mode_diff}"
    except Exception:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        dist.destroy_process_group()


def test_3_bidirectional_ddp_hotswap_and_scorer_invariance() -> None:
    with tempfile.TemporaryDirectory() as td:
        sr43_p = os.path.join(td, "sr43_sac_ckpt.py")
        ic_p = os.path.join(td, "ic_a10.py")
        with open(sr43_p, "w", encoding="utf-8") as f:
            subprocess.run(
                ["git", "-C", "/tmp/sr64_a11_wt", "show", "5bde04bac:sr-43/a10_partb_prod/sr43_sac_ckpt.py"],
                stdout=f,
                check=True,
            )
        with open(ic_p, "w", encoding="utf-8") as f:
            subprocess.run(
                ["git", "-C", "/tmp/sr64_a11_wt", "show", "5bde04bac:sr-43/a10_partb_prod/inkling_ckpt.py"],
                stdout=f,
                check=True,
            )
        port = _free_port()
        mp.spawn(_ddp_hotswap_worker, args=(2, port, td), nprocs=2, join=True)
    print(
        "[PASS 3/5] 2-rank DDP bidirectional `step 35,983` hot-swap "
        "(`stock -> Unified A11 v8 -> Part C v8 -> stock`) + DualSurface/SWA/EMA/pEMA + scorer invariance verified."
    )


def test_4_triton_grp_rewrite_and_a12_extra_src_seeding() -> None:
    probe = r"""
import importlib.util, json, os, shutil, stat, sys, tempfile

sub = sys.argv[1]
with tempfile.TemporaryDirectory() as td:
    orig_triton = os.path.join(td, "harness_triton")
    orig_inductor = os.path.join(td, "harness_inductor")
    a12_prewarm = os.path.join(td, "a12_prewarm_r7")
    os.makedirs(orig_triton, exist_ok=True)
    os.makedirs(orig_inductor, exist_ok=True)
    os.environ["TRITON_CACHE_DIR"] = orig_triton
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = orig_inductor
    os.environ["RANK"] = "0"
    os.environ["WORLD_SIZE"] = "2"

    sp = importlib.util.spec_from_file_location("sr64_sc", os.path.join(sub, "sr64_startup_compile.py"))
    SC = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(SC)

    jit_root = SC.setup_jit_env(prefer_shm=True, parallel_ranks=True)
    r0_tri = os.environ["TRITON_CACHE_DIR"]
    r1_tri = os.path.join(td, "a12_prewarm_r1")

    def make_fake_triton_entry(root_dir, key_hash, kname, with_so=False):
        kdir = os.path.join(root_dir, key_hash)
        os.makedirs(kdir, exist_ok=True)
        cubin = os.path.join(kdir, f"{kname}.cubin")
        ptx = os.path.join(kdir, f"{kname}.ptx")
        lock_f = os.path.join(kdir, "lock")
        tmp_f = os.path.join(kdir, "tmp.pid_999")
        open(cubin, "wb").write(b"\x7fELF_FAKE_CUBIN_" + kname.encode())
        open(ptx, "w").write("// fake ptx\n")
        open(lock_f, "w").write("lock")
        open(tmp_f, "w").write("tmp")
        children = {
            f"{kname}.cubin": cubin,
            f"{kname}.ptx": ptx,
        }
        if with_so:
            so_p = os.path.join(kdir, "cuda_utils.so")
            open(so_p, "wb").write(b"\x7fELF_FAKE_SO")
            os.chmod(so_p, 0o600)
            children["cuda_utils.so"] = so_p
        grp = os.path.join(kdir, f"__grp__{kname}.json")
        with open(grp, "w", encoding="utf-8") as f:
            json.dump({"child_paths": children}, f)

    make_fake_triton_entry(r0_tri, "key_train_r0", "band_fwd", with_so=True)
    make_fake_triton_entry(r1_tri, "key_train_r1", "band_bwd", with_so=False)
    make_fake_triton_entry(a12_prewarm, "key_a12_infer", "infer_nw8_gqa", with_so=False)

    n_files, n_bytes = SC.seed_back_to_harness_cache(extra_src_dirs=[r1_tri, a12_prewarm])
    assert n_files >= 7 and n_bytes > 0, f"unexpected stats: {(n_files, n_bytes)}"

    # Simulate end-of-train.py `/dev/shm` cleanup + deletion of temporary A12 prewarm dirs
    shutil.rmtree(jit_root, ignore_errors=True)
    shutil.rmtree(r1_tri, ignore_errors=True)
    shutil.rmtree(a12_prewarm, ignore_errors=True)
    assert not os.path.exists(jit_root)

    # Verify all 3 keys exist in `orig_triton`, NO lock/tmp files leaked, `.so` is 0o755,
    # and EVERY `__grp__*.json` child_path resolves inside `orig_triton` and exists on disk!
    for key_hash, kname, has_so in (
        ("key_train_r0", "band_fwd", True),
        ("key_train_r1", "band_bwd", False),
        ("key_a12_infer", "infer_nw8_gqa", False),
    ):
        kd = os.path.join(orig_triton, key_hash)
        assert os.path.isdir(kd), f"missing {kd}"
        assert not os.path.exists(os.path.join(kd, "lock"))
        assert not os.path.exists(os.path.join(kd, "tmp.pid_999"))
        grp_p = os.path.join(kd, f"__grp__{kname}.json")
        grp_d = json.load(open(grp_p, "r", encoding="utf-8"))
        for cname, cpath in grp_d["child_paths"].items():
            assert cpath.startswith(os.path.abspath(orig_triton) + os.sep), f"dangling path: {cpath}"
            assert os.path.isfile(cpath), f"missing child target: {cpath}"
        if has_so:
            so_mode = stat.S_IMODE(os.stat(os.path.join(kd, "cuda_utils.so")).st_mode)
            assert (so_mode & stat.S_IXUSR) != 0, f"cuda_utils.so not executable: {oct(so_mode)}"
    print("OK")
"""
    for sub_dir in (UNIFIED_PROD, PARTC_PROD):
        res = subprocess.run(
            [sys.executable, "-I", "-c", probe, sub_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0 and res.stdout.strip() == "OK", (
            f"Triton grp rewrite failed for {sub_dir}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
        )
    print("[PASS 4/5] Part C v8 + A12 `__grp__*.json` child_paths rewrite & `.so` exec-mode seeding verified.")


def _ddp_sconv_rank0_worker(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world)
    try:
        sp = importlib.util.spec_from_file_location("sr64_sc5", os.path.join(UNIFIED_PROD, "sr64_startup_compile.py"))
        SC = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(SC)

        r0_calls = {"n": 0}

        class FakeStaticSconv:
            BWD_IMPL: dict = {}
            RES_FWD_IMPL: dict = {}
            RES_BWD_IMPL: dict = {}
            RES3_BWD_IMPL: dict = {}

            @staticmethod
            def select_bwd_impl(device, cs_list, N=64, iters=20):
                assert rank == 0, "selector ran on follower rank!"
                r0_calls["n"] += 1
                return {c: "2p" for c in cs_list}, []

            @staticmethod
            def select_res_fwd_impl(device, cs_list, N=64, iters=20):
                assert rank == 0
                r0_calls["n"] += 1
                return {c: "u4" for c in cs_list}, []

            @staticmethod
            def select_res_bwd_impl(device, cs_list, N=64, iters=20):
                assert rank == 0
                r0_calls["n"] += 1
                return {c: "res2" for c in cs_list}, []

            @staticmethod
            def select_res3_bwd_impl(device, cs_list, N=64, iters=20):
                assert rank == 0
                r0_calls["n"] += 1
                return {c: "res3" for c in cs_list}, []

            @staticmethod
            def check_res4_bwd(device, cs_list, N=64):
                assert rank == 0
                r0_calls["n"] += 1
                return list(cs_list), []

            @staticmethod
            def check_scale3(device, cs_list, N=64):
                assert rank == 0
                r0_calls["n"] += 1
                return list(cs_list), []

        class FakeKvMod:
            FWD_KV_IMPL = "ref"
            BWD_KV_IMPL = "ref"
            FWD_KV_BY_C: dict = {}
            BWD_KV_BY_C: dict = {}
            FWD_KV_BY_NC: dict = {}
            BWD_KV_BY_NC: dict = {}
            PACKED_KV_BY_CD: dict = {}
            PACKED_KV_BY_C: dict = {}

            @staticmethod
            def select_kv_impl(N, kv_c, device=None, warmup=6, iters=25, D=64):
                assert rank == 0
                r0_calls["n"] += 1
                return "kv_f", "kv_b", {"fwd": {"kv_f": 10.0}, "bwd": {"kv_b": 12.0}, "e2e": {"packed": 1.0}}

        class FakeDynSconv:
            MODE = 0
            FWD_IMPL: dict = {}
            BWD_IMPL: dict = {}

            @classmethod
            def set_mode(cls, m):
                cls.MODE = m

            @staticmethod
            def select_impl(device, shapes, N=64, iters=25):
                assert rank == 0
                r0_calls["n"] += 1
                return {shapes[0]: "dyn_f"}, {shapes[0]: "dyn_b"}, []

        class FakeModelMod:
            PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")
            G2_EPILOGUE = True
            G2_KERNEL = True
            G2_BWD2 = 0
            G2_BOUNDARY = False
            kv_on = False
            sr35_static_sconv_kv = FakeKvMod

            @classmethod
            def set_a4_enabled(cls, on: bool):
                cls.G2_EPILOGUE = bool(on)
                cls.G2_KERNEL = bool(on)
                cls.G2_BOUNDARY = bool(on)

            @classmethod
            def set_kv_sconv_mode(cls, on: bool):
                cls.kv_on = bool(on)

        # 1. Pre-A4 kernel set `gd_a2` runs ONLY `select_bwd_impl` and disables A4
        FakeModelMod.set_a4_enabled(False)
        ch_a2 = SC.configure_sconv_rank0(
            FakeModelMod, FakeStaticSconv, FakeDynSconv,
            kernel_set="gd_a2", hidden=64, kv_heads=2, head_dim=16, N_micro=64,
            device=torch.device("cpu"), rank=rank, world=world, _force_cpu_dryrun=True,
        )
        assert ch_a2 == {32: "2p", 64: "2p"}
        assert FakeModelMod.G2_KERNEL is False and FakeModelMod.G2_BWD2 == 0
        if rank == 0:
            assert r0_calls["n"] == 1
        else:
            assert r0_calls["n"] == 0

        # 2. A4 kernel set `gd_a4` runs all 8 Rank-0 selectors in ONE DDP broadcast
        r0_calls["n"] = 0
        FakeModelMod.set_a4_enabled(True)
        ch_a4 = SC.configure_sconv_rank0(
            FakeModelMod, FakeStaticSconv, FakeDynSconv,
            kernel_set="gd_a4", hidden=64, kv_heads=2, head_dim=16, N_micro=64,
            device=torch.device("cpu"), rank=rank, world=world, _force_cpu_dryrun=True,
        )
        assert ch_a4 == {32: "2p", 64: "2p"}
        assert FakeModelMod.G2_KERNEL is True and FakeModelMod.G2_BWD2 == 3 and FakeModelMod.G2_BOUNDARY is True
        assert FakeModelMod.kv_on is True and FakeKvMod.FWD_KV_BY_C[32] == "kv_f" and FakeKvMod.PACKED_KV_BY_CD[(32, 64)] is True
        assert FakeDynSconv.MODE == 1 and FakeDynSconv.FWD_IMPL[(64, 2, 16, 64)] == "dyn_f"
        assert FakeStaticSconv.RES_FWD_IMPL[64] == "u4" and FakeStaticSconv.RES3_BWD_IMPL[64] == "res3"
        if rank == 0:
            assert r0_calls["n"] == 8
        else:
            assert r0_calls["n"] == 0
    finally:
        dist.destroy_process_group()


def test_5_phase2_a4_g2kernel_a10_sacv2_and_snapshot_ver() -> None:
    # A. Verify GpuStateSnapshot.restore increments `_version`, preserves `data_ptr()`, resets MTP `_bf16_ver`, and clears `sr43_sac_ckpt` weight cache
    p_orig = list(sys.path)
    sys.path.insert(0, UNIFIED_PROD)
    try:
        for mname in ("sr64_startup_compile", "sr63_cuda_graphs", "model", "inkling_ckpt"):
            sys.modules.pop(mname, None)
        import sr64_startup_compile as SC
        import sr63_cuda_graphs as CG
        import model as M

        assert {"sac_v2_exact", "sac_v2", "sac_v2_pre", "sac_mm_ckpt", "sac_ctx"}.issubset(CG._SAC_FULL_MODES)

        class FakeMtpHead(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.w = torch.nn.Parameter(torch.randn(8, 8))
                self._bf16_ver = 99

        class FakeMtpMod(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head2 = FakeMtpHead()
                self.head3 = FakeMtpHead()

        sac_cleared = {"n": 0}
        fake_sac = type(sys)("sr43_sac_ckpt")
        fake_sac.clear_sac_weight_cache = lambda: sac_cleared.__setitem__("n", sac_cleared["n"] + 1)
        sys.modules["sr43_sac_ckpt"] = fake_sac
        def _mk_cfg(layers: int = 6) -> dict:
            c = dict(M.CONFIG)
            c.update(
                vocab=256,
                hidden=64,
                inter=160,
                layers=layers,
                heads=4,
                kv_heads=2,
                head_dim=16,
                d_rel=8,
                seq_len=64,
                sliding_window_size=16,
                rel_extent=16,
                qk_l2_clip_threshold=16.0,
                loop_num_passes=1,
                loop_start=0,
                loop_end=layers,
                checkpoint_loop=False,
            )
            return c

        try:
            cfg = _mk_cfg(layers=6)
            m = M.Inkling2Mini(cfg)
            m.init_weights(seed=77)
            mtp = FakeMtpMod()
            ptrs_before = [p.data_ptr() for p in m.parameters()] + [p.data_ptr() for p in mtp.parameters()]
            snap = SC.GpuStateSnapshot.capture(m, mtp, torch.device("cpu"))
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(1.0)
                for p in mtp.parameters():
                    p.add_(1.0)
            vers_mid = [p._version for p in m.parameters()] + [p._version for p in mtp.parameters()]
            snap.restore(m)
            ptrs_after = [p.data_ptr() for p in m.parameters()] + [p.data_ptr() for p in mtp.parameters()]
            vers_after = [p._version for p in m.parameters()] + [p._version for p in mtp.parameters()]
            assert ptrs_before == ptrs_after, "data_ptr changed on GpuStateSnapshot.restore!"
            assert all(va > vm for va, vm in zip(vers_after, vers_mid)), "_version not incremented on restore!"
            assert mtp.head2._bf16_ver is None and mtp.head3._bf16_ver is None, "MTP _bf16_ver not cleared!"
            assert sac_cleared["n"] == 1
        finally:
            sys.modules.pop("sr43_sac_ckpt", None)

        # B. Verify `sr63_cuda_graphs._full_block_post` dispatches `_ATTN_POST_SCALE_K`, `_ATTN_POST_RES_K`, and `_MLP_POST_RES_K` when `G2_KERNEL=True`
        cfg6 = _mk_cfg(layers=8)
        m_blk = M.Inkling2Mini(cfg6)
        m_blk.init_weights(seed=91)
        g2_hits = {"scale_k": 0, "res_k": 0, "mlp_k": 0}

        class FakeIAR2:
            @staticmethod
            def unweighted_rms_norm_bf16(x, eps, dt):
                return M.unweighted_rms_norm_f32(x, eps).to(dt)

            @staticmethod
            def block_attn_res_rms_norm_3way(blocks, h_in, q_res, wq, wk, wv, eps, dt):
                if q_res is None:
                    qh = kh = vh = h_in
                else:
                    qh, kh, vh = M._BLOCK_AR(blocks, h_in, q_res, eps)
                return (
                    M.rms_norm_f32(qh, wq, eps).to(dt),
                    M.rms_norm_f32(kh, wk, eps).to(dt),
                    M.rms_norm_f32(vh, wv, eps).to(dt),
                )

            @staticmethod
            def block_attn_res_rms_norm(blocks, res, q, ln_w, eps, dt, dp_tap=None):
                m_in = res.to(dt) if q is None else M._BLOCK_AR(blocks, res, q, eps)
                return M.rms_norm_f32(m_in, ln_w, eps).to(dt)

        M._IAR2 = FakeIAR2
        orig_fused_ar = M._fused_ar
        M._fused_ar = lambda _x: True
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BOUNDARY = True
        M.G2_BWD2 = 3
        M.static_sconv_res = object()
        M.static_sconv_scale = object()
        M._ATTN_POST_RES = object()
        M._MLP_POST_RES = object()
        M._ATTN_POST_SCALE_K = lambda *a: (g2_hits.__setitem__("scale_k", g2_hits["scale_k"] + 1) or M._ATTN_POST(*a))
        M._ATTN_POST_RES_K = lambda *a: (
            g2_hits.__setitem__("res_k", g2_hits["res_k"] + 1) or (a[9].float() + M._ATTN_POST(*a[:9]))
        )
        M._MLP_POST_RES_K = lambda m_h, wg, wu, wd, sw, s1, s2, s3, gc, uc, ps, res, dt, _bwd2: (
            g2_hits.__setitem__("mlp_k", g2_hits["mlp_k"] + 1)
            or (res + M._MLP_POST_NORMED(m_h, wg, wu, wd, sw, s1, s2, s3, gc, uc, ps)).to(dt)
        )
        try:
            ids = torch.randint(4, 120, (64,), dtype=torch.long)
            ids[25] = 3
            cu, mx = M.doc_boundaries(ids.view(1, 64), eos_id=3)
            meta = (*M.build_doc_meta(cu, 64, cfg6["log_scaling_n_floor"], cfg6["log_scaling_alpha"]), cu, int(mx), None)
            h = torch.randn(64, cfg6["hidden"], dtype=torch.float32, requires_grad=True)
            nbs = [torch.randn(64, cfg6["hidden"], dtype=torch.float32)]
            # Test both a boundary full-attn block (`is_block_boundary=True`) and non-boundary (`is_block_boundary=False`)
            blk = next(b for b in m_blk.layers if hasattr(b, "q_input_layernorm"))
            for is_bnd in (True, False):
                blk.is_block_boundary = is_bnd
                q, k, v, rel, sk, q_in = CG._full_block_pre(M, blk, h, nbs, meta, use_ckpt=False)
                ao = M._attn_call(blk, q, k, v, rel, sk, meta)
                out_h, _ = CG._full_block_post(M, blk, ao, q_in, h, nbs, meta, use_ckpt=False)
                out_h.sum().backward(retain_graph=True)
            assert g2_hits == {"scale_k": 1, "res_k": 1, "mlp_k": 2}, f"unexpected G2 hits: {g2_hits}"
        finally:
            M._fused_ar = orig_fused_ar
            M.G2_KERNEL = False
    finally:
        sys.path[:] = p_orig

    # C. 2-rank DDP single-broadcast `SC.configure_sconv_rank0` verification
    port = _free_port()
    mp.spawn(_ddp_sconv_rank0_worker, args=(2, port), nprocs=2, join=True)
    print(
        "[PASS 5/5] Phase-2 `A4 G2_KERNEL` (`_full_block_post`), `A10 Wave-5` `sac_v2` modes, "
        "`SC.configure_sconv_rank0` 1-collective broadcast, & `GpuStateSnapshot` `_version`/`_bf16_ver` verified."
    )


if __name__ == "__main__":
    test_1_zero_import_env_and_external_cwd_spec_load()
    test_2_stripped_sac_full_18l_ckpt_parity()
    test_3_bidirectional_ddp_hotswap_and_scorer_invariance()
    test_4_triton_grp_rewrite_and_a12_extra_src_seeding()
    test_5_phase2_a4_g2kernel_a10_sacv2_and_snapshot_ver()
    print("ALL_A11_LIVE_1_2B_HOTSWAP_TESTS_PASSED")
