"""Area A8 Wave-5 Live 1.2B (`gd_a2 + sac_full + A4`) Palindrome & Step-41,980 Hot-Swap Suite.

Evaluates the zero-atomic Area A8 Wave-5 optimizer & backward-overlap stack directly on the live
`w7880` `1.2B` (`step 35,983 -> 41,980`) ladder stack (`gd_a2 + host sac_full + A4`, with deterministic
`scan_r32_u1_w1` pinned across all 4 `inkling_sconv.BWD_IMPL` lookup keys) per `@nanotb-host`
`#aad67c1 #37/#38` and `#dbc99fe #25` Notes 1-5:
  - `off`    : Pure stock `optim_zero1.ShardedInklingMuonH` on `gd_a2 + sac_full + A4` (`0` A8 patches)
  - `b_v5`   : Standalone `Part B_v5` (`sr52_muon_ns.py` v5 `a21caa5d...` ONLY; `0` atomics,
               `0-line diff` to `optim_zero1.py` / `model.py` / `sac_full`, `+0.00 GiB` extra NCCL PGs)
  - `bc_v5`  : Zero-hook `Part B_v5 + Part C_v4` (`sr52_muon_ns.py` v5 + `sr26_optim_elem.py` v4
               `5786d97d...`; `0` atomics across all 28 Triton kernels, `0-line diff` to `optim_zero1.py`,
               `+0.00 GiB` extra NCCL PGs)
  - `abc_v5` : Unified `Part A + Part B_v5 + Part C_v4` (`a8_bwd_overlap.py` `3275bee2...` +
               `sr52_muon_ns.py` v5 + `sr26_optim_elem.py` v4; `0` atomics across all 28 Triton kernels,
               `-0.45 GiB` persistent grad buffers)

Full mode (`is_smoke=False`) runs symmetric 8-arm palindrome `ABCDDCBA` (`10` warmup + `30` measured =
`40` steps/arm, matching `#aad67c1 #38` FA3 rerun-spread window) plus a `step 41,980` (`70%` WSD segment
start on `total_steps = 59,971`) `rank_state_dict` hot-swap & `torch.inference_mode()` gate.
Smoke mode (`is_smoke=True`) runs `ABCD` (`1` warmup + `2` measured = `3` steps/arm) plus the `step 41,980`
hot-swap & `torch.inference_mode()` gate inside the Rule-10 `60s` smoke lane.

Zero import-time side effects, zero `os.environ` mutations, zero `torch._dynamo.config` limit mutations,
and zero collectives inside `finally` blocks.
"""
from __future__ import annotations

import gc
import json
import os
import time
import traceback
import types

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

import cuda_kernels as CK
import inkling_ckpt
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import optim_zero1 as OZ
import sr43_sac_ckpt

try:
    import sr35_static_sconv_kv
except ImportError:
    sr35_static_sconv_kv = None  # type: ignore[assignment]


LIVE_12B_SPEC: dict = dict(
    label="1.2B",
    size_tag="1.2b",
    layers=18,
    hidden=2048,
    inter=5696,
    heads=16,
    kv_heads=4,
    head_dim=128,
    qk_l2_clip=16.0,
    batch=32,
    micro=1,
    act_ckpt=1,
    host_ref_ms=2631.0,
    host_ref_reserved_gib=64.73,
    host_cap_reserved_gib=72.0,
    switch_step=41980,
    switch_total_steps=59971,
)

FULL_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("A1", "off"),
    ("B1", "b_v5"),
    ("C1", "bc_v5"),
    ("D1", "abc_v5"),
    ("D2", "abc_v5"),
    ("C2", "bc_v5"),
    ("B2", "b_v5"),
    ("A2", "off"),
)

SMOKE_ARM_PLAN: tuple[tuple[str, str], ...] = (
    ("A1", "off"),
    ("B1", "b_v5"),
    ("C1", "bc_v5"),
    ("D1", "abc_v5"),
)

_SKIP_CLS_ATTRS = frozenset({"__dict__", "__weakref__", "__doc__", "__module__"})


def _capture_stock_oz_snapshot() -> dict:
    cls = OZ.ShardedInklingMuonH
    return {
        "oz": dict(OZ.__dict__),
        "cls": {k: v for k, v in cls.__dict__.items() if k not in _SKIP_CLS_ATTRS},
    }


def _restore_stock_oz(snap: dict) -> None:
    cls = OZ.ShardedInklingMuonH
    oz_ref = snap["oz"]
    cls_ref = snap["cls"]
    for k in list(OZ.__dict__.keys()):
        if k not in oz_ref and not k.startswith("__"):
            delattr(OZ, k)
    for k, v in oz_ref.items():
        if not k.startswith("__"):
            setattr(OZ, k, v)
    for k in list(cls.__dict__.keys()):
        if k not in cls_ref and k not in _SKIP_CLS_ATTRS:
            delattr(cls, k)
    for k, v in cls_ref.items():
        if k not in _SKIP_CLS_ATTRS:
            setattr(cls, k, v)


def _configure_a8_mode(
    mode: str,
    *,
    stock_snap: dict,
    a8o_mod,
    sr52_mod,
    sr26_mod,
) -> tuple[bool, bool, bool]:
    """Configure exact Area A8 mode (`off`, `b_v5`, `bc_v5`, `abc_v5`) without touching `os.environ`."""
    _restore_stock_oz(stock_snap)
    if sr52_mod is not None:
        sr52_mod.ENABLED = False
        sr52_mod.NS_IMPL.clear()
        sr52_mod.clear_workspaces()

    if mode == "off":
        OZ.ShardedInklingMuonH.A8_OVERLAP_ENABLED = False
        return False, False, False
    if mode == "b_v5":
        OZ.ShardedInklingMuonH.A8_OVERLAP_ENABLED = False
        sr52_mod.install_into_optim_zero1(OZ, enabled=True)
        return False, True, False
    if mode == "bc_v5":
        OZ.ShardedInklingMuonH.A8_OVERLAP_ENABLED = False
        sr52_mod.install_into_optim_zero1(OZ, enabled=True)
        sr26_mod.install_into_optim_zero1(OZ)
        return False, True, True
    if mode == "abc_v5":
        OZ.ShardedInklingMuonH.A8_OVERLAP_ENABLED = True
        sr52_mod.install_into_optim_zero1(OZ, enabled=True)
        sr26_mod.install_into_optim_zero1(OZ)
        sr26_mod.install_into_a8_overlap(a8o_mod)
        return True, True, True
    raise ValueError(f"Unknown A8 mode: {mode!r}")


def _pin_deterministic_a4_bwd(N_micro: int, kv_heads: int, head_dim: int) -> None:
    """Pin zero-atomic `scan_r32_u1_w1` across all 4 `inkling_sconv.BWD_IMPL` lookup keys (`inkling_sconv.py:165-171`)."""
    n_i, kv_i, hd_i = int(N_micro), int(kv_heads), int(head_dim)
    inkling_sconv.BWD_IMPL[("kv", n_i, kv_i, hd_i)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[("kv", kv_i, hd_i)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(n_i, kv_i, hd_i)] = "scan_r32_u1_w1"
    inkling_sconv.BWD_IMPL[(kv_i, hd_i)] = "scan_r32_u1_w1"


def configure_live_12b_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    compile_on: bool,
    is_smoke: bool,
) -> dict:
    """Configure exact `w7880` live `1.2B` stack: `gd_a2 + host sac_full + A4` (`scan_r32_u1_w1` 4-key pinned)."""
    sel_iters = 5 if is_smoke else 20
    hid_c = int(LIVE_12B_SPEC["hidden"])
    kv_heads = int(LIVE_12B_SPEC["kv_heads"])
    head_dim = int(LIVE_12B_SPEC["head_dim"])
    kv_c = kv_heads * head_dim

    inkling_sconv.patch(M)
    inkling_static_sconv.patch(M)
    inkling_ckpt.patch(M)
    sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=bool(compile_on and device.type == "cuda"))
    inkling_ckpt.MODE = "sac_full"
    inkling_ckpt._PLAN_CACHE.clear()
    sr43_sac_ckpt._SAC_PLAN_CACHE.clear()

    kernel_set = M.configure_kernel_set("gd_joint_opt", size="1.2b")
    M.set_a4_enabled(True)
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True

    iaf = getattr(M, "inkling_attn_fused", None) or getattr(M, "_FA", None)
    if iaf is not None and hasattr(iaf, "set_a2_attn_mode"):
        iaf.set_a2_attn_mode("a2")
        if hasattr(iaf, "_GL_STATE"):
            iaf._GL_STATE.clear()
        if hasattr(iaf, "_BOUNDS_CACHE"):
            iaf._BOUNDS_CACHE.clear()
        if hasattr(iaf, "_BOUNDS_OWNER"):
            iaf._BOUNDS_OWNER = (None, None, -1, -1)

    info: dict = {
        "kernel_set": kernel_set,
        "ckpt_mode": inkling_ckpt.MODE,
        "a2_attn_mode": getattr(iaf, "A2_ATTN_MODE", None) if iaf is not None else None,
        "gl_fwd_a2": bool(getattr(iaf, "GL_FWD_A2", False)) if iaf is not None else False,
        "gl_dq128": bool(getattr(iaf, "GL_DQ128", False)) if iaf is not None else False,
        "gl_dkv_a2": bool(getattr(iaf, "GL_DKV_A2", False)) if iaf is not None else False,
    }

    if device.type == "cuda":
        # Use exact host-pinned deterministic static A4 launch configs (`#dbc99fe #25` Note 4 & `#aad67c1 #38`)
        # with zero runtime `select_*` timing loops, and explicitly pin all 4 `inkling_sconv.BWD_IMPL` lookup keys.
        for _dname in ("BWD_IMPL", "RES_BWD_IMPL", "RES3_BWD_IMPL"):
            if hasattr(inkling_static_sconv, _dname):
                getattr(inkling_static_sconv, _dname).clear()
        if sr35_static_sconv_kv is not None:
            for _dname in ("FWD_KV_BY_C", "BWD_KV_BY_C", "PACKED_KV_PROJ"):
                _dobj = getattr(sr35_static_sconv_kv, _dname, None)
                if isinstance(_dobj, dict):
                    _dobj.clear()
            M.set_kv_sconv_mode(True)
        inkling_sconv.set_mode(1)
        inkling_sconv.FWD_IMPL.clear()
        inkling_sconv.BWD_IMPL.clear()
        _pin_deterministic_a4_bwd(N_micro=int(N_micro), kv_heads=kv_heads, head_dim=head_dim)
        M.G2_EPILOGUE = True
        M.G2_KERNEL = True
        M.G2_BWD2 = 3
        M.G2_BOUNDARY = True
        info["sconv_dyn_fwd"] = {str(k): v for k, v in inkling_sconv.FWD_IMPL.items()}
        info["sconv_dyn_bwd"] = {str(k): v for k, v in inkling_sconv.BWD_IMPL.items()}
        info["g2_bwd2"] = int(M.G2_BWD2)
        info["g2_boundary"] = bool(M.G2_BOUNDARY)
        info["use_kv_sconv"] = bool(M.USE_KV_SCONV)
        torch.cuda.empty_cache()

    if compile_on and device.type == "cuda":
        if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
            torch._dynamo.reset()
        if hasattr(sr43_sac_ckpt, "reset_sac_compiled_helpers"):
            sr43_sac_ckpt.reset_sac_compiled_helpers()
        if hasattr(sr43_sac_ckpt, "compile_sac_helpers"):
            sr43_sac_ckpt.compile_sac_helpers()
        M.compile_blocks()
        OZ.compile_optim_helpers()

    return info


def restore_130m_clock_stack(device: torch.device) -> None:
    """Restore clean 130M module state & Dynamo cache before the clocked 130M training segment."""
    iaf = getattr(M, "inkling_attn_fused", None) or getattr(M, "_FA", None)
    if iaf is not None and hasattr(iaf, "set_a2_attn_mode"):
        iaf.set_a2_attn_mode("gd_joint_opt")
        if hasattr(iaf, "_GL_STATE"):
            iaf._GL_STATE.clear()
        if hasattr(iaf, "_BOUNDS_CACHE"):
            iaf._BOUNDS_CACHE.clear()
        if hasattr(iaf, "_BOUNDS_OWNER"):
            iaf._BOUNDS_OWNER = (None, None, -1, -1)
    inkling_ckpt.set_policy_fn(None)
    inkling_ckpt.set_mode("legacy_split")
    sr43_sac_ckpt._SAC_PLAN_CACHE.clear()
    M.set_a4_enabled(False)
    if device.type == "cuda" and hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "reset"):
        torch._dynamo.reset()
        if hasattr(sr43_sac_ckpt, "reset_sac_compiled_helpers"):
            sr43_sac_ckpt.reset_sac_compiled_helpers()


def run_live_12b_a4_suite(
    *,
    stream,
    ctok,
    canon_lut,
    phi_arr,
    device: torch.device,
    rank: int,
    world: int,
    seed: int,
    lr_mult: float,
    seq_len: int,
    ce_chunk: int,
    mtp_cap: int,
    compile_on: bool,
    is_smoke: bool,
    warmup_steps: int,
    measure_steps: int,
    out_dir: str,
    build_model_config_fn,
    loader_cls,
    mtp_adapter_cls,
    step_wsd_fn,
    aux_sched_fn,
    a8o_mod,
    sr52_mod,
    sr26_mod,
) -> tuple[dict, list[str]]:
    """Run Wave-5 Area A8 `1.2B` (`gd_a2 + sac_full + A4`) palindrome + `step 41,980` hot-swap suite."""
    t_suite0 = time.perf_counter()
    log_lines: list[str] = []

    def _emit(line: str) -> None:
        if rank == 0:
            print(line, flush=True)
            log_lines.append(line)

    spec = LIVE_12B_SPEC
    B = int(spec["batch"]) if world >= 8 else max(world * int(spec["micro"]), world * 2)
    micro = int(spec["micro"])
    B_local = B // world
    n_micro = B_local // micro
    T = int(seq_len)
    N_micro = micro * T
    eos_id = int(ctok.eos_id)

    stack_info = configure_live_12b_stack(
        device=device, rank=rank, world=world, N_micro=N_micro, compile_on=compile_on, is_smoke=is_smoke
    )
    if device.type == "cuda":
        assert inkling_sconv.BWD_IMPL.get(("kv", int(N_micro), 4, 128)) == "scan_r32_u1_w1"
        assert inkling_sconv.BWD_IMPL.get(("kv", 4, 128)) == "scan_r32_u1_w1"
        assert inkling_sconv.BWD_IMPL.get((int(N_micro), 4, 128)) == "scan_r32_u1_w1"
        assert inkling_sconv.BWD_IMPL.get((4, 128)) == "scan_r32_u1_w1"
        assert inkling_sconv._default_bwd_cfg(N_micro, 4, 128, paired=True) == inkling_sconv.BWD_VARIANTS["scan_r32_u1_w1"]
        assert stack_info["ckpt_mode"] == "sac_full"
        assert stack_info["a2_attn_mode"] == "a2"

    stock_oz_snap = _capture_stock_oz_snapshot()

    surf_specials = (
        *ctok.special_tokens.values(),
        *getattr(ctok, "system_bodies", {}).values(),
        ctok.bos_id,
        ctok.eos_id,
    )
    surf_rows_all = LEX.surface_rows(ctok.pb, canon_lut, specials=surf_specials).to(device=device, dtype=torch.long)
    phi_lut_gpu = torch.from_numpy(phi_arr).to(device=device, dtype=torch.long)
    has_conj_vocab = bool(np.sum(phi_arr >= 0) > 0)

    shape_ns = types.SimpleNamespace(
        layers=spec["layers"],
        hidden=spec["hidden"],
        inter=spec["inter"],
        heads=spec["heads"],
        kv_heads=spec["kv_heads"],
        head_dim=spec["head_dim"],
        qk_l2_clip=spec["qk_l2_clip"],
        seq_len=T,
        act_ckpt=spec["act_ckpt"],
    )
    mcfg = build_model_config_fn(shape_ns, ctok)
    total_steps = max(1, stream.n // B)
    n_run = int(warmup_steps) + int(measure_steps)

    model = M.Inkling2Mini(mcfg).to(device)
    model.init_weights(seed)
    model.surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.embed.weight.data, surf_rows_all)
    model.head_surface_rows = surf_rows_all
    LEX.zero_non_owner_(model.lm_head.weight.data, surf_rows_all)

    mtp_cap_micro = max(16, min(int(mtp_cap) // n_micro, N_micro))
    mtp_mod = mtp_adapter_cls(mcfg["hidden"], eps=mcfg["eps"]).to(device)
    mtp_mod.init_weights(seed)
    mtp_params = list(mtp_mod.parameters())
    mtp_flat_numel = sum(p.numel() for p in mtp_params)
    mtp_flat_buf = torch.zeros(mtp_flat_numel, dtype=torch.float32, device=device)
    mtp_flat_views = []
    off_m = 0
    for p in mtp_params:
        nm = p.numel()
        fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
        mtp_flat_views.append(fv)
        p.grad = fv
        off_m += nm

    init_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    init_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}

    mtp_ws = CK.DenseBF16CEWorkspace(
        chunk=mtp_cap_micro, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=1, alloc_wgrad=False
    )
    mtp_zero_amask = torch.zeros(mtp_cap_micro, dtype=torch.float32, device=device)
    ce_chunk_eff = min(int(ce_chunk), N_micro)
    ce_ws = CK.DenseBF16CEWorkspace(
        chunk=ce_chunk_eff, vocab=ctok.vocab_size, hidden=mcfg["hidden"], device=device, world=world,
        surf_rows=model.head_surface_rows,
    )
    gW_acc = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
    args_stats_out = [
        torch.zeros((), dtype=torch.float32, device=device),
        torch.zeros((), dtype=torch.float32, device=device),
    ]
    head_works: list = []

    batch_mult = float(B) / 16.0
    sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
    base_scale = ((512.0 / float(mcfg["hidden"])) ** 0.5) * float(lr_mult) * sde_mult
    peak_lr = 0.02 * base_scale
    peak_adam_lr = 0.008 * base_scale
    peak_mtp_lr = 0.003 * base_scale
    sched_warm = min(200, max(1, total_steps // 100))

    anneal_min = 0.15
    w_dead_lut = torch.tensor([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_ctx_lut = torch.tensor([0.0, 0.04, 0.28, 0.0, 0.28, 0.36, 0.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_src_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=torch.float32, device=device)
    w_synth_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=device)
    w_copy_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=torch.float32, device=device)
    mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
    conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

    ev_bwd_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    ev_step_end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None

    def _sync_dev() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize()

    def _empty_dev() -> None:
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def _reset_peak() -> None:
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def _make_opt_and_mtp(mode: str, tot_steps_override: int | None = None):
        use_a, use_b, use_c = _configure_a8_mode(
            mode, stock_snap=stock_oz_snap, a8o_mod=a8o_mod, sr52_mod=sr52_mod, sr26_mod=sr26_mod
        )
        eff_tot = int(tot_steps_override) if tot_steps_override is not None else total_steps
        opt = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, eff_tot // 20)),
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )
        assert bool(getattr(sr52_mod, "ENABLED", False)) == use_b
        assert bool(getattr(opt, "_sr26_active", False)) == (use_c and sr26_mod._use_triton_for_device(device))
        ov_obj = getattr(opt, "_a8_overlap", None)
        can_ov = (device.type == "cuda") or (os.environ.get("NANOTB_CPU_HOOK_TEST") == "1")
        assert bool(ov_obj is not None and ov_obj.enabled) == (use_a and can_ov and world > 1)
        if ov_obj is not None and ov_obj.enabled:
            ov_obj.bind_mtp_module(mtp_params, mtp_flat_views, mtp_flat_buf)
        if compile_on and device.type == "cuda":
            opt.warmup_compiled_helpers()

        use_sr26_mtp = use_c and (sr26_mod is not None)
        m_opt = torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=(device.type == "cuda" and not use_sr26_mtp),
        )
        if use_sr26_mtp:
            m_opt._sr26_mtp_engine = sr26_mod.make_mtp_adam_engine(
                m_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0
            )
        return opt, m_opt, use_a, use_b, use_c

    def _exec_step(
        opt,
        mtp_opt,
        use_part_a: bool,
        ids_bl: torch.Tensor,
        cats_bl: torch.Tensor,
        *,
        step_1idx: int,
        sched_total_steps: int,
        sched_warmup_steps: int,
        zero_lr: bool = False,
        update_w7880_avgs: bool = False,
    ) -> tuple[torch.Tensor, float]:
        t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
            step_1idx=step_1idx,
            total_steps=sched_total_steps,
            peak_lr=peak_lr,
            warmup_steps=sched_warmup_steps,
            anneal_min=anneal_min,
        )
        if zero_lr:
            lr_cur = 0.0
        adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
        af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
            t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
        )
        w_lut_cur = (
            af_dead * w_dead_lut + af_cur * w_ctx_lut + af_src * w_src_lut
            + w6_cur * w_synth_lut + w7_cur * w_copy_lut
        )
        mtp_active = (lam2_cur > 0.0 or lam3_cur > 0.0)
        micro_inputs = []
        w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
        w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)

        for m_i in range(n_micro):
            ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
            cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
            cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
            tgt_2d = torch.roll(ids_2d, -1, dims=1)
            cat_tgt_2d = torch.roll(cats_2d, -1, dims=1)
            boundary = (ids_2d == eos_id) | (tgt_2d == eos_id)
            boundary[:, -1] = True
            valid = (~boundary).reshape(-1)
            vf = valid.to(torch.float32)
            ids_1d = ids_2d.reshape(-1)
            tgt_1d = tgt_2d.reshape(-1)
            cat_idx = cat_tgt_2d.reshape(-1).long()
            w_m = w_lut_cur.index_select(0, cat_idx) * vf
            a_mask_m = ((cat_idx == 6) | (cat_idx == 7)).to(torch.float32) * vf
            w_tot_sum = w_tot_sum + w_m.sum()

            if beta_conj_cur > 0.0:
                raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                use_conj = conj_cat_lut.index_select(0, cat_idx) & valid
                conj_m = torch.where(use_conj, raw_phi, -1)
            else:
                conj_m = None

            idx2 = idx3 = w2_sel = w3_sel = None
            if mtp_active:
                N_loc = valid.shape[0]
                if lam2_cur > 0.0 and N_loc >= 2:
                    valid2 = valid[:-1] & valid[1:]
                    w2_cand = mtp_cat_lut.index_select(0, cat_idx[1:]) * valid2.to(torch.float32)
                    k2 = min(mtp_cap_micro, N_loc - 1)
                    jitter2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).to(torch.float32))
                    _, idx2 = torch.topk(w2_cand + jitter2, k=k2, largest=True, sorted=False)
                    w2_sel = w2_cand.index_select(0, idx2)
                    w2_tot_sum = w2_tot_sum + w2_sel.sum()
                if lam3_cur > 0.0 and N_loc >= 3:
                    valid3 = valid[:-2] & valid[1:-1] & valid[2:]
                    w3_cand = mtp_cat_lut.index_select(0, cat_idx[2:]) * valid3.to(torch.float32)
                    k3 = min(mtp_cap_micro, N_loc - 2)
                    jitter3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).to(torch.float32))
                    _, idx3 = torch.topk(w3_cand + jitter3, k=k3, largest=True, sorted=False)
                    w3_sel = w3_cand.index_select(0, idx3)
                    w3_tot_sum = w3_tot_sum + w3_sel.sum()

            micro_inputs.append((ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel))

        w_stats = torch.stack([w_tot_sum, w2_tot_sum, w3_tot_sum])
        w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None

        opt.zero_grads()
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            if p.grad is not fv:
                p.grad = fv
        head_works.clear()
        if gW_acc is not None:
            gW_acc.zero_()

        loss_step = torch.zeros((), dtype=torch.float32, device=device)
        W_det = opt.head_act.detach() if mtp_active else None
        emb_det = None
        if mtp_active:
            emb_det = model.embed.weight.detach()
            if model.surface_rows is not None and model.surface_rows.numel() > 0:
                emb_det = LEX.compose_vocab(emb_det, model.surface_rows)

        for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
            is_last = (m_i == n_micro - 1)
            h = model.hidden(ids_1d, cu, mx)
            if head_drop_cur > 0.0 and model.training:
                h = F.dropout(h, p=head_drop_cur, training=True)
            if n_micro == 1:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
            else:
                loss_m = CK.FusedDenseBF16CE.apply(
                    h, opt.head_act, tgt_1d, w_m, a_mask_m,
                    w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_stats_out,
                    conj_m, beta_conj_cur, True, 0.0,
                )
                gW_acc.add_(ce_ws.gW_fp32_pad)
                if is_last:
                    if world > 1 and dist.get_backend() != "gloo":
                        head_works.append(
                            dist.reduce_scatter_tensor(opt.g_head_sh, gW_acc, op=dist.ReduceOp.AVG, async_op=True)
                        )
                    elif world > 1:
                        head_works.append(dist.all_reduce(gW_acc, op=dist.ReduceOp.AVG, async_op=True))
                    else:
                        opt.g_head_sh.copy_(gW_acc[: opt.g_head_sh.shape[0]])

            loss_step = loss_step + loss_m.detach()
            tot_m = loss_m
            mtp_used_last: list[torch.nn.Parameter] = []
            if mtp_active:
                if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                    m2 = idx2.numel()
                    h2_in = h.index_select(0, idx2)
                    e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                    z2 = mtp_mod.head2(h2_in, e1_2)
                    tgt2 = tgt_1d.index_select(0, idx2 + 1)
                    loss2 = CK.FusedDenseBF16CE.apply(
                        z2, W_det, tgt2, w2_sel, mtp_zero_amask[:m2],
                        w_stats[1], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam2_cur * loss2
                    if is_last:
                        mtp_used_last.extend(mtp_mod.head2.parameters())
                if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                    m3 = idx3.numel()
                    h3_in = h.index_select(0, idx3)
                    e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                    e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                    z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                    tgt3 = tgt_1d.index_select(0, idx3 + 2)
                    loss3 = CK.FusedDenseBF16CE.apply(
                        z3, W_det, tgt3, w3_sel, mtp_zero_amask[:m3],
                        w_stats[2], None, 8.0, mtp_ws, None, None, None,
                        None, 0.0, False, 0.0,
                    )
                    tot_m = tot_m + lam3_cur * loss3
                    if is_last:
                        mtp_used_last.extend(mtp_mod.head3.parameters())

            a8_overlapped = False
            if is_last and use_part_a:
                mtp_lr_cur = (peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))) if (mtp_active and lr_cur > 0.0) else 0.0
                gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
                a8_overlapped = opt.begin_backward_overlap(
                    lr=lr_cur,
                    adam_lr=adam_lr_cur,
                    gW_full_or_pad=gW_src,
                    head_works_list=head_works,
                    mom_cd_frac=mom_cd_cur,
                    batch_mult=batch_mult,
                    fball_radius_scale=1.0,
                    mtp_active=mtp_active,
                    mtp_used_params=mtp_used_last,
                    mtp_opt=mtp_opt,
                    mtp_lr=mtp_lr_cur,
                )
            tot_m.backward()

        t_bwd_cpu = time.perf_counter()
        if ev_bwd_end is not None:
            ev_bwd_end.record()

        mtp_work = None
        if mtp_active and not a8_overlapped and world > 1:
            for fv, p in zip(mtp_flat_views, mtp_params):
                if p.grad is not fv:
                    if p.grad is not None:
                        fv.copy_(p.grad)
                    p.grad = fv
            mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)

        gW_src = gW_acc if (n_micro > 1) else ce_ws.gW_fp32_pad
        opt.step(
            lr_cur, adam_lr_cur, gW_src, head_works,
            mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0,
        )

        if mtp_active and not a8_overlapped:
            if mtp_work is not None:
                mtp_work.wait()
            if lr_cur > 0.0:
                mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                mtp_eng = getattr(mtp_opt, "_sr26_mtp_engine", None)
                if mtp_eng is not None and mtp_eng.use_triton:
                    pg0 = mtp_opt.param_groups[0]
                    b1_m, b2_m = pg0.get("betas", (0.9, 0.98))
                    mtp_eng.step_and_clip(
                        lr_0=mtp_lr, wd_0=float(pg0.get("weight_decay", 0.01)),
                        lr_1=mtp_lr, wd_1=float(pg0.get("weight_decay", 0.01)),
                        b1=float(b1_m), b2=float(b2_m), eps=float(pg0.get("eps", 1e-8)),
                        adam_opt=mtp_opt,
                    )
                else:
                    mtp_norm = mtp_flat_buf.norm()
                    mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                    for grp in mtp_opt.param_groups:
                        grp["lr"] = mtp_lr
                    mtp_opt.step()

        if update_w7880_avgs and not zero_lr:
            if step_1idx % 6 == 0:
                opt.update_swa(include_late=True)
            if step_1idx % 4 == 0:
                opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=4.0)

        if ev_step_end is not None:
            ev_step_end.record()
        return loss_step, (time.perf_counter() - t_bwd_cpu) * 1000.0

    def _cleanup_opt(opt) -> None:
        ov_obj = getattr(opt, "_a8_overlap", None)
        if ov_obj is not None:
            ov_obj.destroy_comm_groups()
        if sr52_mod is not None:
            sr52_mod.clear_workspaces()

    def _run_arm(arm_id: str, mode: str) -> dict:
        sw_step0 = int(spec["switch_step"])
        sw_tot = int(spec["switch_total_steps"])
        sw_warm = 200

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_flat_buf.zero_()
        for fv, p in zip(mtp_flat_views, mtp_params):
            p.grad = fv

        opt, mtp_opt, use_a, _, use_c = _make_opt_and_mtp(mode, tot_steps_override=sw_tot)

        # Untimed zero-LR compile/JIT warmup at exact w7880 70% switch regime, then full state & HBM reset
        w_ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        wb_ids, wb_cats = w_ld.next(device)
        w_ld.stop()
        model.train()
        _exec_step(
            opt, mtp_opt, use_a, wb_ids, wb_cats,
            step_1idx=sw_step0, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm,
            zero_lr=True, update_w7880_avgs=False,
        )
        _sync_dev()
        del wb_ids, wb_cats

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_flat_buf.zero_()
        use_sr26_mtp = use_c and (sr26_mod is not None)
        mtp_opt = torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01,
            fused=(device.type == "cuda" and not use_sr26_mtp),
        )
        if use_sr26_mtp:
            mtp_opt._sr26_mtp_engine = sr26_mod.make_mtp_adam_engine(
                mtp_opt, mtp_params, mtp_flat_buf, max_grad_norm=1.0
            )
        opt.reset_from_model()
        opt.zero_grads()
        # Pre-allocate all 4 FP32 weight-average lists (`swa`, `swa_late`, `ema_fast`, `ema_slow`) to match live w7880 @ 70%
        opt.update_swa(include_late=True)
        opt.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=4.0)
        gc.collect()
        _empty_dev()
        _reset_peak()

        torch.manual_seed(133700 + seed * 100 + rank)
        np.random.seed(133700 + seed * 100 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(133700 + seed * 100 + rank)
        ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        model.train()

        ms_loc: list[float] = []
        opt_ms_loc: list[float] = []
        ls_gpu: list[torch.Tensor] = []
        for s_i in range(n_run):
            ids_b, cats_b = ld.next(device)
            _sync_dev()
            t0 = time.perf_counter()
            ls_v, opt_cpu_ms = _exec_step(
                opt, mtp_opt, use_a, ids_b, cats_b,
                step_1idx=sw_step0 + s_i, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm,
                zero_lr=False, update_w7880_avgs=True,
            )
            _sync_dev()
            ms_loc.append((time.perf_counter() - t0) * 1000.0)
            opt_ms_loc.append(float(ev_bwd_end.elapsed_time(ev_step_end)) if ev_bwd_end is not None else opt_cpu_ms)
            ls_gpu.append(ls_v.detach())
            if (s_i + 1) == 1 or (s_i + 1) % 10 == 0 or (s_i + 1) == n_run:
                _emit(
                    "A8_W5_12B_HEARTBEAT "
                    + json.dumps({
                        "arm": arm_id,
                        "mode": mode,
                        "step": s_i + 1,
                        "n_run": n_run,
                        "ms_r0": round(ms_loc[-1], 2),
                        "opt_ms_r0": round(opt_ms_loc[-1], 2),
                        "loss_r0": round(float(ls_gpu[-1].item()), 6),
                    })
                )
        ld.stop()

        alloc_gib_loc = float(torch.cuda.max_memory_allocated(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        resv_gib_loc = float(torch.cuda.max_memory_reserved(device) / (2 ** 30)) if device.type == "cuda" else 0.0
        t_ms = torch.tensor(ms_loc, dtype=torch.float64, device=device)
        t_opt_ms = torch.tensor(opt_ms_loc, dtype=torch.float64, device=device)
        t_mem_loc = torch.tensor([alloc_gib_loc, resv_gib_loc], dtype=torch.float64, device=device)
        t_ls_r0 = torch.stack(ls_gpu).to(torch.float64)
        t_ls_mean = t_ls_r0.clone()

        mem_per_rank = [t_mem_loc.clone() for _ in range(world)]
        if world > 1:
            dist.all_reduce(t_ms, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_opt_ms, op=dist.ReduceOp.MAX)
            dist.all_reduce(t_ls_mean, op=dist.ReduceOp.AVG)
            dist.all_gather(mem_per_rank, t_mem_loc)

        alloc_per_rank = [round(float(x[0].item()), 3) for x in mem_per_rank]
        resv_per_rank = [round(float(x[1].item()), 3) for x in mem_per_rank]

        w_idx = min(int(warmup_steps), max(0, len(ms_loc) - 1))
        ms_max_list = t_ms.cpu().tolist()
        opt_ms_max_list = t_opt_ms.cpu().tolist()
        out = {
            "arm": arm_id,
            "mode": mode,
            "ms_max": ms_max_list,
            "opt_ms_max": opt_ms_max_list,
            "steady_median_ms": round(float(np.median(ms_max_list[w_idx:])), 3),
            "steady_mean_ms": round(float(np.mean(ms_max_list[w_idx:])), 3),
            "steady_opt_median_ms": round(float(np.median(opt_ms_max_list[w_idx:])), 3),
            "peak_allocated_gib_max": round(max(alloc_per_rank), 3),
            "peak_allocated_gib_per_rank": alloc_per_rank,
            "peak_reserved_gib_max": round(max(resv_per_rank), 3),
            "peak_reserved_gib_per_rank": resv_per_rank,
            "within_72gib_cap": bool(max(resv_per_rank) <= float(spec["host_cap_reserved_gib"])),
            "ls_mean": t_ls_mean.cpu().tolist(),
            "ls_r0": t_ls_r0.cpu().tolist(),
        }

        _cleanup_opt(opt)
        del mtp_opt, opt
        gc.collect()
        _empty_dev()

        _emit(
            "A8_W5_12B_ARM "
            + json.dumps({
                "arm": arm_id,
                "mode": mode,
                "steady_median_ms": out["steady_median_ms"],
                "steady_mean_ms": out["steady_mean_ms"],
                "steady_opt_median_ms": out["steady_opt_median_ms"],
                "peak_reserved_gib_max": out["peak_reserved_gib_max"],
                "peak_reserved_gib_per_rank": out["peak_reserved_gib_per_rank"],
                "peak_allocated_gib_max": out["peak_allocated_gib_max"],
                "step1_loss_mean": round(float(out["ls_mean"][0]), 6),
                "final_loss_mean": round(float(out["ls_mean"][-1]), 6),
            })
        )
        return out

    def _run_step41980_hotswap() -> dict:
        """Verify `step 41,980` (`70%` WSD segment start) `rank_state_dict` hot-swap + `inference_mode` parity."""
        sw_step = int(spec["switch_step"])
        sw_tot = int(spec["switch_total_steps"])
        sw_warm = 200

        hs_ld = loader_cls(stream, B, rank, world, 42 + seed, start_step=0, pin=(device.type == "cuda"))
        b1_ids, b1_cats = hs_ld.next(device)
        b2_ids, b2_cats = hs_ld.next(device)
        hs_ld.stop()

        # 1. Advance stock `off` at step 41,980 (with SWA + SWA_late + PEMA active) AND check Stage-1 MTP step-1 parity
        s1_mtp_losses: dict[str, float] = {}
        for m_s1 in ("off", "b_v5", "bc_v5", "abc_v5"):
            model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
            mtp_flat_buf.zero_()
            opt_s1, mtp_s1, use_a_s1, _, _ = _make_opt_and_mtp(m_s1, tot_steps_override=sw_tot)
            torch.manual_seed(900001 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(900001 + rank)
            model.train()
            ls1_t, _ = _exec_step(
                opt_s1, mtp_s1, use_a_s1, b1_ids, b1_cats,
                step_1idx=1, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm, zero_lr=False,
            )
            ls2_t, _ = _exec_step(
                opt_s1, mtp_s1, use_a_s1, b2_ids, b2_cats,
                step_1idx=2, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm, zero_lr=False,
            )
            _sync_dev()
            t_s2 = ls2_t.detach().to(torch.float64)
            if world > 1:
                dist.all_reduce(t_s2, op=dist.ReduceOp.AVG)
            s1_mtp_losses[m_s1] = float(t_s2.item())
            _cleanup_opt(opt_s1)
            del mtp_s1, opt_s1
            gc.collect()
            _empty_dev()

        model.load_state_dict({k: v.to(device) for k, v in init_sd.items()})
        mtp_mod.load_state_dict({k: v.to(device) for k, v in init_mtp_sd.items()})
        mtp_flat_buf.zero_()
        opt_off, mtp_off, _, _, _ = _make_opt_and_mtp("off", tot_steps_override=sw_tot)
        opt_off.update_swa(include_late=True)
        opt_off.update_ema(beta_fast=0.94, beta_slow=0.98, pema_gamma=4.0)
        torch.manual_seed(941980 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(941980 + rank)
        model.train()
        _exec_step(
            opt_off, mtp_off, False, b1_ids, b1_cats,
            step_1idx=sw_step, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm,
            zero_lr=False, update_w7880_avgs=True,
        )
        _sync_dev()
        ckpt_model_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        ckpt_mtp_sd = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
        import copy as _copy
        ckpt_rank_sd = opt_off.rank_state_dict()
        _sh_keys = (
            "w_act_tot", "head_act_pad", "adam_state",
            "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam",
        )
        _sh_obj = [_copy.deepcopy({k: ckpt_rank_sd[k] for k in _sh_keys}) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(_sh_obj, src=0)
        ckpt_shared_sd = _sh_obj[0]

        torch.manual_seed(941981 + rank)
        if device.type == "cuda":
            torch.cuda.manual_seed(941981 + rank)
        ls_ref_t, _ = _exec_step(
            opt_off, mtp_off, False, b2_ids, b2_cats,
            step_1idx=sw_step + 1, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm,
            zero_lr=False, update_w7880_avgs=True,
        )
        _sync_dev()
        ls_ref = t_tmp = ls_ref_t.detach().to(torch.float64)
        if world > 1:
            t_tmp = ls_ref.clone()
            dist.all_reduce(t_tmp, op=dist.ReduceOp.AVG)
        ref_loss_41981 = float(t_tmp.item())
        ref_p_sh = {k: v.detach().cpu().clone() for k, v in opt_off.P_sh.items()}
        ref_head_sh = opt_off.head_sh.detach().cpu().clone()
        ref_folded = opt_off.export_folded_eval_state_dict(use_ema_slow=False)

        # Verify `0` saved tensors + exact 32K-window logit equality under `torch.inference_mode()` vs `torch.no_grad()`
        eval_ids = b2_ids[0:1].contiguous()
        eval_cu, eval_mx = M.doc_boundaries(eval_ids, eos_id=eos_id)
        eval_1d = eval_ids.reshape(-1)
        model.eval()
        saved_cnt = [0]
        with torch.inference_mode():
            with torch.autograd.graph.saved_tensors_hooks(
                lambda x: (saved_cnt.__setitem__(0, saved_cnt[0] + 1) or x),
                lambda x: x,
            ):
                h_inf = model.hidden(eval_1d, eval_cu, eval_mx)
                logits_inf = F.linear(h_inf[:64].float(), opt_off.head_act.float())
        with torch.no_grad():
            h_ng = model.hidden(eval_1d, eval_cu, eval_mx)
            logits_ng = F.linear(h_ng[:64].float(), opt_off.head_act.float())
        inf_vs_ng_max = float((logits_inf - logits_ng).abs().max().item())
        _cleanup_opt(opt_off)
        del mtp_off, opt_off
        gc.collect()
        _empty_dev()

        # 2. Hot-swap `ckpt_rank_sd` from `off` @ step 41,980 into `b_v5`, `bc_v5`, and `abc_v5` -> step 41,981
        swaps: dict[str, dict] = {}
        for m_name in ("b_v5", "bc_v5", "abc_v5"):
            model.load_state_dict({k: v.to(device) for k, v in ckpt_model_sd.items()})
            mtp_mod.load_state_dict({k: v.to(device) for k, v in ckpt_mtp_sd.items()})
            mtp_flat_buf.zero_()
            opt_m, mtp_m, use_a_m, _, _ = _make_opt_and_mtp(m_name, tot_steps_override=sw_tot)
            opt_m.load_rank_state_dict(ckpt_rank_sd, _copy.deepcopy(ckpt_shared_sd))
            model.train()
            torch.manual_seed(941981 + rank)
            if device.type == "cuda":
                torch.cuda.manual_seed(941981 + rank)
            ls_m_t, _ = _exec_step(
                opt_m, mtp_m, use_a_m, b2_ids, b2_cats,
                step_1idx=sw_step + 1, sched_total_steps=sw_tot, sched_warmup_steps=sw_warm,
                zero_lr=False, update_w7880_avgs=True,
            )
            _sync_dev()
            t_m = ls_m_t.detach().to(torch.float64)
            if world > 1:
                dist.all_reduce(t_m, op=dist.ReduceOp.AVG)
            m_loss = float(t_m.item())
            m_folded = opt_m.export_folded_eval_state_dict(use_ema_slow=False)
            max_fp32_diff = float((opt_m.head_sh.detach().cpu() - ref_head_sh).abs().max().item())
            for k, rv_sh in ref_p_sh.items():
                d_sh = float((opt_m.P_sh[k].detach().cpu() - rv_sh).abs().max().item())
                if d_sh > max_fp32_diff:
                    max_fp32_diff = d_sh
            fp32_t = torch.tensor([max_fp32_diff], dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(fp32_t, op=dist.ReduceOp.MAX)
            max_w_diff = 0.0
            if rank == 0 and ref_folded is not None and m_folded is not None:
                for k, rv in ref_folded.items():
                    if torch.is_floating_point(rv):
                        d = float((rv.float() - m_folded[k].float()).abs().max().item())
                        if d > max_w_diff:
                            max_w_diff = d
            w_t = torch.tensor([max_w_diff], dtype=torch.float64, device=device)
            if world > 1:
                dist.broadcast(w_t, src=0)
            swaps[m_name] = {
                "step41981_abs_dloss_vs_off": round(abs(m_loss - ref_loss_41981), 8),
                "step41981_max_fp32_master_diff_vs_off": round(float(fp32_t.item()), 8),
                "step41981_max_bf16_weight_diff_vs_off": round(float(w_t.item()), 8),
            }
            del m_folded
            _cleanup_opt(opt_m)
            del mtp_m, opt_m
            gc.collect()
            _empty_dev()

        del ref_folded, ckpt_model_sd, ckpt_mtp_sd, ckpt_rank_sd, b1_ids, b1_cats, b2_ids, b2_cats
        hs_res = {
            "switch_step": sw_step,
            "total_steps": sw_tot,
            "inference_mode_saved_tensors": int(saved_cnt[0]),
            "inference_mode_vs_no_grad_max_logit_diff": round(inf_vs_ng_max, 8),
            "stage1_mtp_step2_abs_dloss_vs_off": {
                k: round(abs(s1_mtp_losses[k] - s1_mtp_losses["off"]), 8) for k in ("b_v5", "bc_v5", "abc_v5")
            },
            "off_step41981_loss": round(ref_loss_41981, 6),
            "hotswap_from_off_at_41980": swaps,
        }
        _emit("A8_W5_12B_STEP41980_HOTSWAP " + json.dumps(hs_res))
        return hs_res

    arm_plan = SMOKE_ARM_PLAN if is_smoke else FULL_ARM_PLAN
    arm_runs: dict[str, dict] = {}
    hotswap_info: dict = {}
    try:
        for arm_id, mode in arm_plan:
            arm_runs[arm_id] = _run_arm(arm_id, mode)
        hotswap_info = _run_step41980_hotswap()
    finally:
        # Leave Unified A8 v5 (`abc_v5`) cleanly enabled on `OZ` for the subsequent clocked 130M segment
        _configure_a8_mode(
            "abc_v5", stock_snap=stock_oz_snap, a8o_mod=a8o_mod, sr52_mod=sr52_mod, sr26_mod=sr26_mod
        )
        del init_sd, init_mtp_sd, gW_acc, ce_ws, mtp_ws, mtp_zero_amask, mtp_mod, model, surf_rows_all, phi_lut_gpu
        restore_130m_clock_stack(device)
        gc.collect()
        _empty_dev()

    def _pair_diff(a: dict, b: dict) -> dict:
        dm = [abs(a["ls_mean"][i] - b["ls_mean"][i]) for i in range(n_run)]
        dr = [abs(a["ls_r0"][i] - b["ls_r0"][i]) for i in range(n_run)]
        return {
            "step1_abs_dloss_mean": round(dm[0], 8),
            "max_abs_dloss_mean": round(max(dm), 8),
            "final_abs_dloss_mean": round(dm[-1], 8),
            "step1_abs_dloss_r0": round(dr[0], 8),
            "max_abs_dloss_r0": round(max(dr), 8),
            "final_abs_dloss_r0": round(dr[-1], 8),
        }

    mode_to_arms = {
        "off": [arm_runs[k] for k in ("A1", "A2") if k in arm_runs],
        "b_v5": [arm_runs[k] for k in ("B1", "B2") if k in arm_runs],
        "bc_v5": [arm_runs[k] for k in ("C1", "C2") if k in arm_runs],
        "abc_v5": [arm_runs[k] for k in ("D1", "D2") if k in arm_runs],
    }
    off_arms = mode_to_arms["off"]
    off_med = float(np.mean([x["steady_median_ms"] for x in off_arms]))
    off_opt_med = float(np.mean([x["steady_opt_median_ms"] for x in off_arms]))
    off_resv = max(x["peak_reserved_gib_max"] for x in off_arms)

    modes_summary: dict[str, dict] = {}
    for m_key, a_list in mode_to_arms.items():
        med_ms = float(np.mean([x["steady_median_ms"] for x in a_list]))
        mean_ms = float(np.mean([x["steady_mean_ms"] for x in a_list]))
        opt_ms = float(np.mean([x["steady_opt_median_ms"] for x in a_list]))
        resv_max = max(x["peak_reserved_gib_max"] for x in a_list)
        alloc_max = max(x["peak_allocated_gib_max"] for x in a_list)
        resv_ranks = [max(x["peak_reserved_gib_per_rank"][r] for x in a_list) for r in range(world)]
        alloc_ranks = [max(x["peak_allocated_gib_per_rank"][r] for x in a_list) for r in range(world)]
        cross_pairs = {}
        for x_arm in a_list:
            for o_arm in off_arms:
                if x_arm["arm"] != o_arm["arm"]:
                    cross_pairs[f"{x_arm['arm']}_vs_{o_arm['arm']}"] = _pair_diff(x_arm, o_arm)
        entry: dict = {
            "arms": [x["arm"] for x in a_list],
            "steady_median_ms": round(med_ms, 3),
            "steady_mean_ms": round(mean_ms, 3),
            "delta_ms_vs_off": round(med_ms - off_med, 3),
            "speedup_x_vs_off": round(off_med / max(1e-6, med_ms), 5),
            "speedup_pct_vs_off": round(100.0 * (off_med - med_ms) / max(1e-6, off_med), 3),
            "steady_opt_exposed_ms": round(opt_ms, 3),
            "opt_exposed_saved_ms_vs_off": round(off_opt_med - opt_ms, 3),
            "peak_reserved_gib_max": round(resv_max, 3),
            "delta_reserved_gib_vs_off": round(resv_max - off_resv, 3),
            "peak_reserved_gib_per_rank": resv_ranks,
            "peak_allocated_gib_max": round(alloc_max, 3),
            "peak_allocated_gib_per_rank": alloc_ranks,
            "within_72gib_cap": bool(resv_max <= float(spec["host_cap_reserved_gib"])),
            "cross_pairs_vs_off": cross_pairs,
        }
        if len(a_list) == 2:
            entry["rerun_pair"] = _pair_diff(a_list[0], a_list[1])
        modes_summary[m_key] = entry

    summary = {
        "suite": "a8_w5_live_12b_gda2_sac_full_a4",
        "is_smoke": bool(is_smoke),
        "arm_order": "".join(k for k, _ in arm_plan),
        "warmup_steps": int(warmup_steps),
        "measured_steps": int(measure_steps),
        "n_run_per_arm": int(n_run),
        "stack_info": stack_info,
        "host_ref_ms": spec["host_ref_ms"],
        "host_ref_reserved_gib": spec["host_ref_reserved_gib"],
        "modes": modes_summary,
        "step41980_hotswap": hotswap_info,
        "arms": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("ms_max", "opt_ms_max")}
            for k, v in arm_runs.items()
        },
        "suite_wall_s": round(time.perf_counter() - t_suite0, 2),
    }

    _emit("A8_W5_12B_MODES " + json.dumps(modes_summary))
    _emit("A8_W5_12B_SUMMARY " + json.dumps({
        "arm_order": summary["arm_order"],
        "n_run_per_arm": summary["n_run_per_arm"],
        "suite_wall_s": summary["suite_wall_s"],
        "off_ms": modes_summary["off"]["steady_median_ms"],
        "b_v5_ms": modes_summary["b_v5"]["steady_median_ms"],
        "bc_v5_ms": modes_summary["bc_v5"]["steady_median_ms"],
        "abc_v5_ms": modes_summary["abc_v5"]["steady_median_ms"],
        "b_v5_delta_ms": modes_summary["b_v5"]["delta_ms_vs_off"],
        "bc_v5_delta_ms": modes_summary["bc_v5"]["delta_ms_vs_off"],
        "abc_v5_delta_ms": modes_summary["abc_v5"]["delta_ms_vs_off"],
        "off_resv_gib": modes_summary["off"]["peak_reserved_gib_max"],
        "b_v5_resv_gib": modes_summary["b_v5"]["peak_reserved_gib_max"],
        "bc_v5_resv_gib": modes_summary["bc_v5"]["peak_reserved_gib_max"],
        "abc_v5_resv_gib": modes_summary["abc_v5"]["peak_reserved_gib_max"],
        "hotswap_41980": hotswap_info,
    }))
    if rank == 0:
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "a8_w5_live_12b_a4.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary, log_lines
