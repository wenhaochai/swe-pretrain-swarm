"""Area A7 Wave-2 `Gen-17` (`Part 1 Gen-14r3 a9e30f5d + Part 2 Gen-6r2 71cd943a + Part 3 v15r2 79c4b8b2`)
Live-`1.2B` (`gd_a2 + host-stripped sac_full + A4` w/ `scan_r32_u1_w1` pinned, `#aad67c1 #37/#38` & `#dbc99fe #25`)
40-Step Live-Checkpoint `ABBA` (`step 41,980` `70%` switch window & `step 35,983` `60%` segment),
Per-Rank Reserved-HBM Audit (`<= 72.0 GiB`, incl. `step 53,000` `SWA+SWA_late+PEMA`), and Bidirectional Hot-Swap Suite.
"""
from __future__ import annotations

import copy
import gc
import json
import math
import statistics
import time
import traceback

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_raw_ckpt

import cuda_kernels as CK
import inkling_attn_fused
import inkling_sconv
import inkling_static_sconv
import lexical as LEX
import model as M
import mtp_kernels as MK
import optim_zero1 as OZ
import sr35_static_sconv_kv
import sr43_sac_ckpt
import stock_cuda_kernels as CK_STOCK
import stock_lexical as LEX_STOCK


RESERVED_CAP_GIB = 72.0
PINNED_1P2B_DYN_BWD = "scan_r32_u1_w1"
LIVE_1P2B_TOTAL_STEPS = 59972
LIVE_STEP_60PCT = 35983
LIVE_STEP_70PCT = 41980
LIVE_STEP_88PCT = 53000


def summarize_ms(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0, "median": 0.0, "p10": 0.0, "p90": 0.0, "mean": 0.0}
    sv = sorted(float(x) for x in vals)
    n = len(sv)
    return {
        "n": n,
        "median": round(float(statistics.median(sv)), 3),
        "p10": round(sv[max(0, int(0.10 * (n - 1)))], 3),
        "p90": round(sv[min(n - 1, int(0.90 * (n - 1)))], 3),
        "mean": round(float(sum(sv) / n), 3),
    }


def install_host_stripped_sac_full(model_mod, *, compile_helpers: bool) -> dict:
    saved = {
        "grad_ckpt": getattr(model_mod, "grad_ckpt", None),
        "fire_cb": getattr(sr43_sac_ckpt, "_fire_a9_pre_mlp_cb", None),
        "sac_mm_fn": getattr(sr43_sac_ckpt, "sac_mm_linear_swiglu", None),
    }
    if compile_helpers and torch.cuda.is_available():
        sr43_sac_ckpt.compile_sac_helpers()
    sr43_sac_ckpt._fire_a9_pre_mlp_cb = lambda _wg: None
    cur_sac_mm = getattr(sr43_sac_ckpt, "sac_mm_linear_swiglu", None)
    if getattr(cur_sac_mm, "_sr27_is_mlp_wrapper", False):
        sr43_sac_ckpt.sac_mm_linear_swiglu = cur_sac_mm._sr27_inner_fn

    def _host_stripped_grad_ckpt(fn, *args, use_reentrant=False, **kw):
        if isinstance(fn, model_mod.Block) and not kw:
            return sr43_sac_ckpt.sac_full_block(model_mod, fn, *args)
        if not torch.is_grad_enabled():
            return fn(*args, **kw)
        return _torch_raw_ckpt(fn, *args, use_reentrant=use_reentrant, **kw)

    model_mod.grad_ckpt = _host_stripped_grad_ckpt
    return saved


def restore_from_stripped_sac_full(model_mod, saved: dict) -> None:
    if saved.get("fire_cb") is not None:
        sr43_sac_ckpt._fire_a9_pre_mlp_cb = saved["fire_cb"]
    if saved.get("sac_mm_fn") is not None:
        sr43_sac_ckpt.sac_mm_linear_swiglu = saved["sac_mm_fn"]
    if saved.get("grad_ckpt") is not None:
        model_mod.grad_ckpt = saved["grad_ckpt"]


def _rank0_bcast(rank: int, world: int, default_val, fn, label: str):
    box = [default_val, None]
    if rank == 0:
        try:
            box = [fn(), None]
        except BaseException:
            err_s = traceback.format_exc()
            print(f"[{label}] rank-0 exception:\n{err_s}", flush=True)
            box = [default_val, err_s]
    if dist.is_initialized() and world > 1:
        dist.broadcast_object_list(box, src=0)
    if box[1] is not None:
        raise RuntimeError(f"{label} failed on rank 0:\n{box[1]}")
    return box[0]


def _reset_compiled_and_gl_state() -> None:
    if hasattr(torch, "_dynamo"):
        torch._dynamo.reset()
    if hasattr(inkling_attn_fused, "_GL_STATE"):
        inkling_attn_fused._GL_STATE.clear()
    if hasattr(inkling_attn_fused, "_GL_REPORT"):
        inkling_attn_fused._GL_REPORT.clear()
    if hasattr(inkling_attn_fused, "_BOUNDS_CACHE") and isinstance(inkling_attn_fused._BOUNDS_CACHE, dict):
        inkling_attn_fused._BOUNDS_CACHE.clear()
    if hasattr(inkling_attn_fused, "_BOUNDS_OWNER") and isinstance(inkling_attn_fused._BOUNDS_OWNER, dict):
        inkling_attn_fused._BOUNDS_OWNER.clear()
    sr43_sac_ckpt._COMPILED = False
    sr43_sac_ckpt._ATTN_GATE_FWD = sr43_sac_ckpt._attn_gate_fwd_eager
    sr43_sac_ckpt._ATTN_GATE_BWD = sr43_sac_ckpt._attn_gate_bwd_eager
    sr43_sac_ckpt._SWIGLU_FWD = sr43_sac_ckpt._swiglu_fwd_eager
    sr43_sac_ckpt._SWIGLU_BWD_ACT = sr43_sac_ckpt._swiglu_bwd_and_act_eager
    sr43_sac_ckpt._POST_ATTN_SCALE = sr43_sac_ckpt._post_attn_scale_eager
    sr43_sac_ckpt._POST_ATTN_SCALE_ADD = sr43_sac_ckpt._post_attn_scale_add_eager
    sr43_sac_ckpt._POST_MLP_TAIL = sr43_sac_ckpt._post_mlp_tail_eager
    sr43_sac_ckpt._SCONV_SCALE_BWD = sr43_sac_ckpt._sconv_scale_bwd_eager
    sr43_sac_ckpt._POST_ATTN_SCALE_ADD_BWD = sr43_sac_ckpt._post_attn_scale_add_bwd_eager
    sr43_sac_ckpt._POST_MLP_TAIL_BWD = sr43_sac_ckpt._post_mlp_tail_bwd_eager
    M._COMPILE_KW = None
    M._SLIDE_PRE_STOCK_COMP = None
    M._SLIDE_PRE_KV_COMP = None


def configure_live_a4_stack(
    *,
    device: torch.device,
    rank: int,
    world: int,
    N_micro: int,
    D: int,
    KV: int,
    hd: int,
    iters: int = 12,
) -> dict:
    C_kv = KV * hd
    cs_list = sorted({D, C_kv})
    M.set_a4_enabled(True)
    inkling_sconv.set_mode(1)
    inkling_sconv.set_paired_kv(True)
    inkling_sconv.set_packed_kv_proj(True)

    bwd_default = {c: "triton" for c in cs_list}
    if device.type == "cuda" and hasattr(inkling_static_sconv, "select_bwd_impl"):
        bwd_ch = _rank0_bcast(
            rank, world, bwd_default,
            lambda: inkling_static_sconv.select_bwd_impl(device, cs_list, N=N_micro, iters=iters)[0],
            "a4_select_bwd_impl",
        )
    else:
        bwd_ch = bwd_default
    inkling_static_sconv.BWD_IMPL.clear()
    inkling_static_sconv.BWD_IMPL.update(bwd_ch)

    g2_lv = 0
    if device.type == "cuda":
        if hasattr(inkling_static_sconv, "select_res_bwd_impl"):
            o2 = _rank0_bcast(
                rank, world, {},
                lambda: inkling_static_sconv.select_res_bwd_impl(device, [D], N=N_micro, iters=iters)[0],
                "a4_select_res_bwd_impl",
            )
            inkling_static_sconv.RES_BWD_IMPL.clear()
            inkling_static_sconv.RES_BWD_IMPL.update(o2)
            if o2:
                g2_lv = 1
        if hasattr(inkling_static_sconv, "select_res3_bwd_impl"):
            o3 = _rank0_bcast(
                rank, world, {},
                lambda: inkling_static_sconv.select_res3_bwd_impl(device, [D], N=N_micro, iters=iters)[0],
                "a4_select_res3_bwd_impl",
            )
            inkling_static_sconv.RES3_BWD_IMPL.clear()
            inkling_static_sconv.RES3_BWD_IMPL.update(o3)
            if o3:
                g2_lv = 2
        if g2_lv >= 2 and hasattr(inkling_static_sconv, "check_res4_bwd"):
            o4 = _rank0_bcast(
                rank, world, [],
                lambda: list(inkling_static_sconv.check_res4_bwd(device, [D], N=N_micro)[0] or []),
                "a4_check_res4_bwd",
            )
            if D in (o4 or []):
                g2_lv = 3
        if g2_lv >= 3 and hasattr(inkling_static_sconv, "check_scale3"):
            o5 = _rank0_bcast(
                rank, world, [],
                lambda: list(inkling_static_sconv.check_scale3(device, [D], N=N_micro)[0] or []),
                "a4_check_scale3",
            )
            if D in (o5 or []):
                g2_lv = 4

    M.G2_EPILOGUE = True
    M.G2_KERNEL = True
    M.G2_BWD2 = min(g2_lv, 3) if device.type == "cuda" else 0
    M.G2_BOUNDARY = (g2_lv >= 4)

    kv_pick = ("stock", "stock")
    if sr35_static_sconv_kv is not None and device.type == "cuda" and hasattr(sr35_static_sconv_kv, "select_kv_impl"):
        kv_o = _rank0_bcast(
            rank, world, [sr35_static_sconv_kv.FWD_KV_IMPL, sr35_static_sconv_kv.BWD_KV_IMPL],
            lambda: list(sr35_static_sconv_kv.select_kv_impl(int(N_micro), C_kv, device=device, warmup=4, iters=iters)[:2]),
            "a4_select_kv_impl",
        )
        sr35_static_sconv_kv.FWD_KV_IMPL = kv_o[0]
        sr35_static_sconv_kv.BWD_KV_IMPL = kv_o[1]
        sr35_static_sconv_kv.FWD_KV_BY_C[C_kv] = kv_o[0]
        sr35_static_sconv_kv.BWD_KV_BY_C[C_kv] = kv_o[1]
        kv_pick = (kv_o[0], kv_o[1])
        M.set_kv_sconv_mode(True)

    dyn_f_ch: dict = {}
    dyn_b_ch: dict = {}
    if device.type == "cuda" and hasattr(inkling_sconv, "select_impl"):
        d_obj = _rank0_bcast(
            rank, world, [{}, {}],
            lambda: list(inkling_sconv.select_impl(device, [(int(N_micro), int(KV), int(hd), int(D))], N=N_micro, iters=iters)[:2]),
            "a4_select_dyn_sconv_impl",
        )
        dyn_f_ch, dyn_b_ch = d_obj[0], d_obj[1]
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.FWD_IMPL.update(dyn_f_ch)
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.update(dyn_b_ch)
    if hd > 64:
        inkling_sconv.BWD_IMPL[("kv", int(KV), int(hd))] = PINNED_1P2B_DYN_BWD
        inkling_sconv.BWD_IMPL[(int(KV), int(hd))] = PINNED_1P2B_DYN_BWD
        inkling_sconv.BWD_IMPL[("kv", int(N_micro), int(KV), int(hd))] = PINNED_1P2B_DYN_BWD
        inkling_sconv.BWD_IMPL[(int(N_micro), int(KV), int(hd))] = PINNED_1P2B_DYN_BWD
        inkling_sconv.BWD_IMPL[(int(N_micro), int(KV), int(hd), int(KV) * int(hd))] = PINNED_1P2B_DYN_BWD

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "g2_level": g2_lv,
        "g2_bwd2": int(M.G2_BWD2),
        "g2_boundary": bool(M.G2_BOUNDARY),
        "sconv_kv_impl": {"fwd": kv_pick[0], "bwd": kv_pick[1]},
        "dyn_sconv_kv_fwd": inkling_sconv.FWD_IMPL.get(("kv", int(N_micro), int(KV), int(hd)), "default"),
        "dyn_sconv_kv_bwd": inkling_sconv.BWD_IMPL.get(("kv", int(N_micro), int(KV), int(hd)), PINNED_1P2B_DYN_BWD),
        "use_packed_kv_proj": bool(inkling_sconv.use_packed_kv_proj(int(N_micro), int(KV), int(hd))),
    }


def reset_a4_to_stock() -> None:
    M.set_a4_enabled(False)
    inkling_sconv.set_mode(0)
    inkling_sconv.FWD_IMPL.clear()
    inkling_sconv.BWD_IMPL.clear()
    inkling_sconv.PACKED_KV_PROJ.clear()
    if hasattr(inkling_static_sconv, "RES_BWD_IMPL"):
        inkling_static_sconv.RES_BWD_IMPL.clear()
    if hasattr(inkling_static_sconv, "RES3_BWD_IMPL"):
        inkling_static_sconv.RES3_BWD_IMPL.clear()


def _snapshot_cpu(model, opt, mtp_mod, mtp_opt, fused_mtp_opt=None) -> dict:
    if fused_mtp_opt is not None:
        fused_mtp_opt.sync_to_torch_opt()
    rsd = opt.rank_state_dict()
    shared_sd = _rank0_bcast(
        opt.rank,
        opt.world,
        {},
        lambda: {
            k: copy.deepcopy(rsd[k])
            for k in ("w_act_tot", "head_act_pad", "adam_state", "swa_adam", "swa_late_adam", "ema_fast_adam", "ema_slow_adam")
            if k in rsd
        },
        "snapshot_cpu_shared_sd",
    )
    mtp_sd_cpu = {k: v.detach().cpu().clone() for k, v in mtp_mod.state_dict().items()}
    mtp_opt_raw = mtp_opt.state_dict()
    mtp_opt_cpu = copy.deepcopy(mtp_opt_raw)
    for st in mtp_opt_cpu.get("state", {}).values():
        for sk, sv in list(st.items()):
            if torch.is_tensor(sv):
                st[sk] = sv.detach().cpu().clone()
    return {
        "model_cpu": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "rank_sd": copy.deepcopy(rsd),
        "shared_sd": copy.deepcopy(shared_sd),
        "mtp_mod_cpu": mtp_sd_cpu,
        "mtp_opt_cpu": mtp_opt_cpu,
    }


def _restore_cpu(snap: dict, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device: torch.device, fused_mtp_opt=None):
    model.load_state_dict({k: v.to(device) for k, v in snap["model_cpu"].items()}, strict=True)
    opt.load_rank_state_dict(copy.deepcopy(snap["rank_sd"]), copy.deepcopy(snap["shared_sd"]))
    opt.zero_grads()
    mtp_mod.load_state_dict({k: v.to(device) for k, v in snap["mtp_mod_cpu"].items()}, strict=True)
    mtp_opt_sd = copy.deepcopy(snap["mtp_opt_cpu"])
    for st in mtp_opt_sd.get("state", {}).values():
        for sk, sv in list(st.items()):
            if torch.is_tensor(sv):
                st[sk] = sv.to(device)
    mtp_opt.load_state_dict(mtp_opt_sd)
    mtp_flat_buf.zero_()
    if fused_mtp_opt is not None:
        fused_mtp_opt.sync_from_torch_opt()


def _gather_rank_mem_gib(device: torch.device, world: int) -> tuple[list[float], list[float]]:
    if device.type != "cuda":
        return [0.0] * world, [0.0] * world
    torch.cuda.synchronize(device)
    alloc_g = float(torch.cuda.max_memory_allocated(device)) / float(1 << 30)
    rsv_g = float(torch.cuda.max_memory_reserved(device)) / float(1 << 30)
    pair = torch.tensor([alloc_g, rsv_g], dtype=torch.float64, device=device)
    if dist.is_initialized() and world > 1 and dist.get_backend() != "gloo":
        out = torch.empty((world, 2), dtype=torch.float64, device=device)
        dist.all_gather_into_tensor(out, pair.unsqueeze(0))
        rows = out.cpu().tolist()
    elif dist.is_initialized() and world > 1:
        chunks = [torch.empty_like(pair) for _ in range(world)]
        dist.all_gather(chunks, pair)
        rows = [c.cpu().tolist() for c in chunks]
    else:
        rows = [pair.cpu().tolist()]
    return [round(r[0], 3) for r in rows], [round(r[1], 3) for r in rows]


def run_live_1p2b_gda2_sacfull_a4_suite(
    *,
    ctok,
    stream,
    surf_rows_all: torch.Tensor,
    phi_lut_gpu: torch.Tensor,
    has_conj_vocab: bool,
    eos_id: int,
    device: torch.device,
    rank: int,
    world: int,
    mtp_cls,
    step_wsd_fn,
    aux_sched_fn,
    loader_cls,
    smoke_mode: bool,
    t_proc0: float,
    hard_wall_s: float,
    cpu_test_geom: bool = False,
) -> dict:
    """Run live `1.2B` (`gd_a2 + host-stripped sac_full + A4`, `scan_r32_u1_w1` pinned) `ABBA` & hot-swap checks."""
    if device.type == "cuda":
        mk_lib = MK.get_mtp_kernels()
        if mk_lib is None:
            raise RuntimeError("SM90 get_mtp_kernels() returned None on CUDA")
        if not CK.verify_dense_bf16_ce(ctok.vocab_size, 512, device):
            raise RuntimeError("CK.verify_dense_bf16_ce failed")

    if cpu_test_geom:
        L, D, I, H, KV, hd, T, B = 6, 256, 512, 4, 2, 128, 128, max(world, 4)
    else:
        L = 18
        D = 2048
        I = 5696
        H = 16
        KV = 4
        hd = 128
        T = min(int(stream.T), 32768)
        B = max(world, 32)
    if B % world != 0:
        B = ((B + world - 1) // world) * world
    bl = B // world
    micro = 1
    n_micro = bl // micro
    N_micro = micro * T
    ce_chunk = min(16384, N_micro)
    mtp_cap_micro = max(16, min(3072 // n_micro, N_micro))
    V = int(ctok.vocab_size)
    eot_tok = ctok.token_to_id("<|eot_id|>")
    eot_id = -1 if eot_tok is None else int(eot_tok)

    mcfg_12b = dict(
        M.CONFIG,
        vocab=V,
        bos_id=int(ctok.bos_id),
        eos_id=int(eos_id),
        eot_id=eot_id,
        layers=L,
        hidden=D,
        inter=I,
        heads=H,
        kv_heads=KV,
        head_dim=hd,
        qk_l2_clip_threshold=16.0,
        seq_len=T,
        sliding_window_size=min(1024, T),
        d_rel=16,
        rel_extent=min(1024, T),
        sconv_kernel_size=4,
        loop_start=min(3, max(0, L - 1)),
        loop_end=L,
        loop_num_passes=1,
        n_layers_per_attn_res_block=3,
        checkpoint_loop=True,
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

    _reset_compiled_and_gl_state()
    M.configure_kernel_set("gd_joint_opt", size="1_2b")
    inkling_attn_fused.set_kernel_set("gd_a2")
    M._InklingTritonAttn = inkling_attn_fused.ACTIVE_ATTN_CLS
    M.ACTIVE_KERNEL_SET = "gd_a2"
    OZ.ShardedInklingMuonH.TAIL_ONLY_ZERO = True
    sr43_sac_ckpt.SAC_STATS["sac_full_visits"] = 0
    saved_sac = install_host_stripped_sac_full(M, compile_helpers=(device.type == "cuda"))
    a4_cfg = configure_live_a4_stack(
        device=device, rank=rank, world=world, N_micro=N_micro, D=D, KV=KV, hd=hd, iters=(4 if smoke_mode else 12)
    )
    if device.type == "cuda":
        M.compile_blocks()
        OZ.compile_optim_helpers()

    ws_holder: dict = {}
    try:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)

        M.LEX = LEX
        model = M.Inkling2Mini(mcfg_12b).to(device)
        model.init_weights(1337)
        sr_12b = surf_rows_all.to(device=device, dtype=torch.long)
        model.surface_rows = sr_12b
        LEX.zero_non_owner_(model.embed.weight.data, sr_12b)
        model.head_surface_rows = sr_12b
        LEX.zero_non_owner_(model.lm_head.weight.data, sr_12b)
        model.train()

        batch_mult = float(B) / 16.0
        sde_mult = (batch_mult ** 0.35) if batch_mult > 1.001 else 1.0
        base_scale = ((512.0 / float(D)) ** 0.5) * 0.90 * sde_mult
        peak_lr = 0.02 * base_scale
        peak_adam_lr = 0.008 * base_scale
        peak_mtp_lr = 0.003 * base_scale
        warmup_steps = min(200, max(1, LIVE_1P2B_TOTAL_STEPS // 100))

        opt = OZ.ShardedInklingMuonH(
            model,
            rank=rank,
            world=world,
            horizon_b2=True,
            mom_warm_steps=min(200, max(2, LIVE_1P2B_TOTAL_STEPS // 20)),
            emb_wd=0.04,
            muon_wd=0.0,
            head_wd=0.0,
            head_row_eq=0.15,
        )
        if device.type == "cuda":
            opt.warmup_compiled_helpers()

        mtp_mod = mtp_cls(D, eps=mcfg_12b["eps"]).to(device)
        mtp_mod.init_weights(1337)
        mtp_params = list(mtp_mod.parameters())
        mtp_flat_buf = torch.zeros(sum(p.numel() for p in mtp_params), dtype=torch.float32, device=device)
        mtp_flat_views = []
        off_m = 0
        for p in mtp_params:
            nm = p.numel()
            fv = mtp_flat_buf[off_m : off_m + nm].view_as(p)
            mtp_flat_views.append(fv)
            p.grad = fv
            off_m += nm
        mtp_opt = torch.optim.AdamW(
            mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
        )
        fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)

        w_tc_shell = 0.36
        w_reply = 0.28
        anneal_min = 0.15
        w_dead_np = np.array([0.11, 0.0, 0.0, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        w_ctx_np = np.array([0.0, 0.04, 0.28, 0.0, w_reply, w_tc_shell, 0.0, 0.0, 0.0], dtype=np.float32)
        w_src_np = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.42], dtype=np.float32)
        w_synth_np = np.zeros(9, dtype=np.float32)
        w_synth_np[6] = 1.0
        w_copy_np = np.zeros(9, dtype=np.float32)
        w_copy_np[7] = 1.0
        mtp_cat_lut = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.50, 1.00, 1.00, 0.0], dtype=torch.float32, device=device)
        conj_cat_lut = torch.tensor([True, False, True, True, False, False, False, False, True], dtype=torch.bool, device=device)

        def _alloc_mode_ws(mode: str):
            ws_holder.clear()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            if mode == "stock":
                ce_ws = CK_STOCK.DenseBF16CEWorkspace(
                    chunk=ce_chunk, vocab=V, hidden=D, device=device, world=world, surf_rows=sr_12b
                )
                mtp_ws = CK_STOCK.DenseBF16CEWorkspace(
                    chunk=mtp_cap_micro, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False
                )
                ws_holder["ce_ws"] = ce_ws
                ws_holder["mtp_ws"] = mtp_ws
                ws_holder["gW_acc"] = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
                ws_holder["args_out"] = torch.zeros((2,), dtype=torch.float32, device=device)
                ws_holder["mtp_z_am"] = torch.zeros((mtp_cap_micro,), dtype=torch.float32, device=device)
            elif mode == "p3_v15":
                ce_ws = CK_STOCK.DenseBF16CEWorkspace(
                    chunk=ce_chunk, vocab=V, hidden=D, device=device, world=world, surf_rows=sr_12b
                )
                mtp_ws = CK_STOCK.DenseBF16CEWorkspace(
                    chunk=mtp_cap_micro, vocab=V, hidden=D, device=device, world=1, alloc_wgrad=False
                )
                prep_ws = MK.StepMTPPrepWorkspace(
                    n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
                    phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
                    eos_id=eos_id, device=device,
                )
                ws_holder["ce_ws"] = ce_ws
                ws_holder["mtp_ws"] = mtp_ws
                ws_holder["prep_ws"] = prep_ws
                ws_holder["gW_acc"] = torch.zeros_like(ce_ws.gW_fp32_pad) if n_micro > 1 else None
                ws_holder["args_out"] = torch.zeros((2,), dtype=torch.float32, device=device)
                ws_holder["mtp_z_am"] = torch.zeros((mtp_cap_micro,), dtype=torch.float32, device=device)
            elif mode == "gen17":
                ce_ws = CK.DenseBF16CEWorkspace(
                    chunk=ce_chunk, vocab=V, hidden=D, device=device, world=world, surf_rows=sr_12b
                )
                mtp_ws = CK.DenseBF16CEWorkspace(
                    chunk=2 * mtp_cap_micro, vocab=V, hidden=D, device=device, world=1,
                    alloc_wgrad=False, alloc_z_cat=False, shared_buf_bf16=ce_ws.buf_bf16, alloc_gz_cat=True,
                )
                prep_ws = MK.StepMTPPrepWorkspace(
                    n_micro=n_micro, micro=micro, seq_len=T, mtp_cap_micro=mtp_cap_micro,
                    phi_lut_gpu=phi_lut_gpu, conj_cat_lut=conj_cat_lut, mtp_cat_lut=mtp_cat_lut,
                    eos_id=eos_id, device=device,
                )
                ws_holder["ce_ws"] = ce_ws
                ws_holder["mtp_ws"] = mtp_ws
                ws_holder["prep_ws"] = prep_ws
                ws_holder["dirty"] = [False]
            else:
                raise ValueError(f"Unknown mode {mode!r}")

        def _next_batch(ld) -> tuple[torch.Tensor, torch.Tensor]:
            ib, cb = ld.next(device)
            if ib.shape[1] != T:
                ib = ib[:, :T].contiguous()
                cb = cb[:, :T].contiguous()
            return ib, cb

        def _step_12b(ids_bl: torch.Tensor, cats_bl: torch.Tensor, step_1idx: int, mode: str, zero_lr: bool = False) -> tuple[float, float]:
            t_frac, lr_cur, af_cur, mom_cd_cur = step_wsd_fn(
                step_1idx=step_1idx, total_steps=LIVE_1P2B_TOTAL_STEPS, peak_lr=peak_lr, warmup_steps=warmup_steps, anneal_min=anneal_min
            )
            if zero_lr:
                lr_cur = 0.0
            adam_lr_cur = peak_adam_lr * (lr_cur / max(1e-12, peak_lr))
            af_dead, af_src, w6_cur, w7_cur, beta_conj_cur, lam2_cur, lam3_cur, head_drop_cur = aux_sched_fn(
                t_frac, has_conj_vocab=has_conj_vocab, use_mtp=True, anneal_min=anneal_min
            )
            mtp_active = bool(lam2_cur > 0.0 or lam3_cur > 0.0)
            w_lut_np = (
                np.float32(af_dead) * w_dead_np
                + np.float32(af_cur) * w_ctx_np
                + np.float32(af_src) * w_src_np
                + np.float32(w6_cur) * w_synth_np
                + np.float32(w7_cur) * w_copy_np
            )
            w_lut_list = [float(x) for x in w_lut_np.tolist()]
            head_works: list = []
            mtp_works: list = []

            if device.type == "cuda":
                torch.cuda.manual_seed(900000 + step_1idx * 17 + rank)
            torch.manual_seed(900000 + step_1idx * 17 + rank)

            if mode == "stock":
                M.LEX = LEX_STOCK
                OZ.LEX = LEX_STOCK
                mtp_mod.head2._use_fused = False
                mtp_mod.head3._use_fused = False
                ce_ws = ws_holder["ce_ws"]
                mtp_ws = ws_holder["mtp_ws"]
                gW_acc = ws_holder["gW_acc"]
                args_out = ws_holder["args_out"]
                mtp_z_am = ws_holder["mtp_z_am"]
                w_lut_gpu = torch.tensor(w_lut_list, dtype=torch.float32, device=device)

                micro_inputs = []
                w_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                w2_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                w3_tot_sum = torch.zeros((), dtype=torch.float32, device=device)
                for m_i in range(n_micro):
                    ids_2d = ids_bl[m_i * micro : (m_i + 1) * micro]
                    cats_2d = cats_bl[m_i * micro : (m_i + 1) * micro]
                    cu, mx = M.doc_boundaries(ids_2d, eos_id=eos_id)
                    tgt_2d = torch.roll(ids_2d, -1, dims=1)
                    cat_2d = torch.roll(cats_2d, -1, dims=1)
                    bnd = (ids_2d == eos_id) | (tgt_2d == eos_id)
                    bnd[:, -1] = True
                    valid = (~bnd).reshape(-1)
                    vf = valid.float()
                    ids_1d = ids_2d.reshape(-1)
                    tgt_1d = tgt_2d.reshape(-1)
                    c_idx = cat_2d.reshape(-1).long()
                    w_m = w_lut_gpu.index_select(0, c_idx) * vf
                    a_mask_m = ((c_idx == 6) | (c_idx == 7)).float() * vf
                    w_tot_sum = w_tot_sum + w_m.sum()
                    if beta_conj_cur > 0.0:
                        raw_phi = phi_lut_gpu.index_select(0, tgt_1d)
                        use_c = conj_cat_lut.index_select(0, c_idx) & valid
                        conj_m = torch.where(use_c, raw_phi, -1)
                    else:
                        conj_m = None
                    idx2 = idx3 = w2_sel = w3_sel = None
                    if mtp_active:
                        N_loc = valid.numel()
                        if lam2_cur > 0.0 and N_loc > 2:
                            v2 = valid[:-1] & valid[1:]
                            w2_cand = mtp_cat_lut.index_select(0, c_idx[1:]) * v2.float()
                            k2 = min(mtp_cap_micro, N_loc - 1)
                            j2 = torch.rand_like(w2_cand) * (1e-4 * (w2_cand > 0.0).float())
                            _, idx2 = torch.topk(w2_cand + j2, k=k2, largest=True, sorted=False)
                            w2_sel = w2_cand.index_select(0, idx2)
                            w2_tot_sum = w2_tot_sum + w2_sel.sum()
                        if lam3_cur > 0.0 and N_loc > 3:
                            v3 = valid[:-2] & valid[1:-1] & valid[2:]
                            w3_cand = mtp_cat_lut.index_select(0, c_idx[2:]) * v3.float()
                            k3 = min(mtp_cap_micro, N_loc - 2)
                            j3 = torch.rand_like(w3_cand) * (1e-4 * (w3_cand > 0.0).float())
                            _, idx3 = torch.topk(w3_cand + j3, k=k3, largest=True, sorted=False)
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
                if gW_acc is not None:
                    gW_acc.zero_()

                loss_step = torch.zeros((), dtype=torch.float32, device=device)
                args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
                args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)
                W_det = opt.head_act.detach() if mtp_active else None
                emb_det = LEX_STOCK.compose_vocab(model.embed.weight.detach(), model.surface_rows) if mtp_active else None

                for m_i, (ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m, idx2, w2_sel, idx3, w3_sel) in enumerate(micro_inputs):
                    is_last = (m_i == n_micro - 1)
                    h = model.hidden(ids_1d, cu, mx)
                    if head_drop_cur > 0.0 and model.training:
                        h = F.dropout(h, p=head_drop_cur, training=True)
                    if n_micro == 1:
                        loss_m = CK_STOCK.FusedDenseBF16CE.apply(
                            h, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_out,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                    else:
                        loss_m = CK_STOCK.FusedDenseBF16CE.apply(
                            h, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_out,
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
                    args_nll_sum = args_nll_sum + args_out[0]
                    args_cnt_sum = args_cnt_sum + args_out[1]
                    loss_step = loss_step + loss_m.detach()
                    tot_m = loss_m
                    if mtp_active:
                        if lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0:
                            m2 = idx2.numel()
                            h2_in = h.index_select(0, idx2)
                            e1_2 = emb_det.index_select(0, tgt_1d.index_select(0, idx2))
                            z2 = mtp_mod.head2(h2_in, e1_2)
                            tgt2 = tgt_1d.index_select(0, idx2 + 1)
                            loss2 = CK_STOCK.FusedDenseBF16CE.apply(
                                z2, W_det, tgt2, w2_sel, mtp_z_am[:m2],
                                w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam2_cur * loss2
                        if lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0:
                            m3 = idx3.numel()
                            h3_in = h.index_select(0, idx3)
                            e1_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3))
                            e2_3 = emb_det.index_select(0, tgt_1d.index_select(0, idx3 + 1))
                            z3 = mtp_mod.head3(h3_in, e1_3, e2_3)
                            tgt3 = tgt_1d.index_select(0, idx3 + 2)
                            loss3 = CK_STOCK.FusedDenseBF16CE.apply(
                                z3, W_det, tgt3, w3_sel, mtp_z_am[:m3],
                                w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0,
                            )
                            tot_m = tot_m + lam3_cur * loss3
                    tot_m.backward()

                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if (mtp_active and world > 1) else None
                gW_src = ce_ws.gW_fp32_pad if n_micro == 1 else gW_acc
                opt.step(lr_cur, adam_lr_cur, gW_src, head_works, mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0)
                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_norm = mtp_flat_buf.norm()
                        mtp_flat_buf.mul_(torch.clamp(1.0 / mtp_norm.clamp(min=1e-12), max=1.0))
                        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                        for pg in mtp_opt.param_groups:
                            pg["lr"] = mtp_lr
                        mtp_opt.step()
                stats_g = torch.stack([loss_step, args_nll_sum / args_cnt_sum.clamp_min(1.0)])
                if world > 1:
                    dist.all_reduce(stats_g, op=dist.ReduceOp.AVG)
                return float(stats_g[0].item()), float(stats_g[1].item())

            if mode == "p3_v15":
                M.LEX = LEX_STOCK
                OZ.LEX = LEX_STOCK
                mtp_mod.head2._use_fused = True
                mtp_mod.head3._use_fused = True
                ce_ws = ws_holder["ce_ws"]
                mtp_ws = ws_holder["mtp_ws"]
                prep_ws = ws_holder["prep_ws"]
                gW_acc = ws_holder["gW_acc"]
                args_out = ws_holder["args_out"]
                mtp_z_am = ws_holder["mtp_z_am"]

                micro_inputs, w_stats = prep_ws.run_prep(
                    ids_bl, cats_bl, w_lut_list, beta_conj_cur, lam2_cur, lam3_cur, M.doc_boundaries, defer_doc_sync=True
                )
                w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
                opt.zero_grads()
                if mtp_active:
                    mtp_flat_buf.zero_()
                    for fv, p in zip(mtp_flat_views, mtp_params):
                        if p.grad is not fv:
                            p.grad = fv
                if gW_acc is not None:
                    gW_acc.zero_()
                loss_step = torch.zeros((), dtype=torch.float32, device=device)
                args_nll_sum = torch.zeros((), dtype=torch.float32, device=device)
                args_cnt_sum = torch.zeros((), dtype=torch.float32, device=device)
                W_det = opt.head_act.detach() if mtp_active else None
                e_step_all = None
                emb_stride = 0
                if mtp_active:
                    emb_det = LEX_STOCK.compose_vocab(model.embed.weight.detach(), model.surface_rows)
                    t0_ids = micro_inputs[0][13]
                    emb_stride = int(t0_ids.numel())
                    if t0_ids.data_ptr() == prep_ws.tok_emb_ids_all.data_ptr():
                        tok_ids_step = prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride]
                    else:
                        tok_ids_step = torch.cat([mi[13] for mi in micro_inputs], dim=0)
                    e_step_all = emb_det.index_select(0, tok_ids_step)
                micro_inputs = prep_ws.resolve_doc_slices(micro_inputs)
                for m_i, (
                    ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
                    idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, _tok_m,
                ) in enumerate(micro_inputs):
                    is_last = (m_i == n_micro - 1)
                    h = model.hidden(ids_1d, cu, mx)
                    if head_drop_cur > 0.0 and model.training:
                        h = F.dropout(h, p=head_drop_cur, training=True)
                    do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
                    do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
                    if do_m2 or do_m3:
                        h_ce, h2_in, h3_in = MK.MTPForkGather.apply(h, idx2 if do_m2 else None, idx3 if do_m3 else None, True)
                    else:
                        h_ce, h2_in, h3_in = h, None, None
                    if n_micro == 1:
                        loss_m = CK_STOCK.FusedDenseBF16CE.apply(
                            h_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], w_work, 1.0, ce_ws, opt.g_head_sh, head_works, args_out,
                            conj_m, beta_conj_cur, True, 0.0,
                        )
                    else:
                        loss_m = CK_STOCK.FusedDenseBF16CE.apply(
                            h_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                            w_stats[0], (w_work if m_i == 0 else None), 1.0, ce_ws, None, None, args_out,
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
                    args_nll_sum = args_nll_sum + args_out[0]
                    args_cnt_sum = args_cnt_sum + args_out[1]
                    loss_step = loss_step + loss_m.detach()
                    if do_m2 and do_m3:
                        e_all = e_step_all[m_i * emb_stride : (m_i + 1) * emb_stride]
                        m2 = idx2.numel()
                        m3 = idx3.numel()
                        mtp_comm = (mtp_flat_buf, mtp_works, None) if (is_last and world > 1) else None
                        z2, z3 = MK.horizon_heads_dual_forward(
                            mtp_mod, h2_in, h3_in, e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3], mtp_comm
                        )
                        l2 = CK_STOCK.FusedDenseBF16CE.apply(
                            z2, W_det, tgt2_pre, w2_sel, mtp_z_am[:m2], w_stats[1], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0
                        )
                        l3 = CK_STOCK.FusedDenseBF16CE.apply(
                            z3, W_det, tgt3_pre, w3_sel, mtp_z_am[:m3], w_stats[2], None, 8.0, mtp_ws, None, None, None, None, 0.0, False, 0.0
                        )
                        (loss_m + lam2_cur * l2 + lam3_cur * l3).backward()
                    else:
                        loss_m.backward()
                mtp_work = mtp_works[0] if mtp_works else (dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True) if (mtp_active and world > 1) else None)
                gW_src_p3 = ce_ws.gW_fp32_pad if n_micro == 1 else gW_acc
                opt.step(lr_cur, adam_lr_cur, gW_src_p3, head_works, mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0)
                if mtp_active:
                    if mtp_work is not None:
                        mtp_work.wait()
                    if lr_cur > 0.0:
                        mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                        fused_mtp_opt.clip_and_step(mtp_lr, zero_grad_after_step=True)
                stats_g = torch.stack([loss_step, args_nll_sum / args_cnt_sum.clamp_min(1.0)])
                if world > 1:
                    dist.all_reduce(stats_g, op=dist.ReduceOp.AVG)
                return float(stats_g[0].item()), float(stats_g[1].item())

            M.LEX = LEX
            OZ.LEX = LEX
            mtp_mod.head2._use_fused = True
            mtp_mod.head3._use_fused = True
            ce_ws = ws_holder["ce_ws"]
            mtp_ws = ws_holder["mtp_ws"]
            prep_ws = ws_holder["prep_ws"]
            dirty = ws_holder["dirty"]

            micro_inputs, w_stats = prep_ws.run_prep(
                ids_bl, cats_bl, w_lut_list, beta_conj_cur, lam2_cur, lam3_cur, M.doc_boundaries, defer_doc_sync=True
            )
            w_work = dist.all_reduce(w_stats, op=dist.ReduceOp.AVG, async_op=True) if world > 1 else None
            opt.zero_grads()
            if dirty[0]:
                mtp_flat_buf.zero_()
                dirty[0] = False
            if mtp_active:
                dirty[0] = True
                for fv, p in zip(mtp_flat_views, mtp_params):
                    if p.grad is not fv:
                        p.grad = fv
            ce_ws.reset_step_stats()
            mtp_ws.release_step_buffers()
            W_det = opt.head_act.detach() if mtp_active else None
            e_step_all = None
            emb_stride_step = 0
            if mtp_active:
                t0_ids = micro_inputs[0][13] if micro_inputs else None
                if t0_ids is not None and t0_ids.numel() > 0:
                    emb_stride_step = int(t0_ids.numel())
                    if t0_ids.data_ptr() == prep_ws.tok_emb_ids_all.data_ptr():
                        tok_ids_step = prep_ws.tok_emb_ids_all.view(-1)[: n_micro * emb_stride_step]
                    else:
                        tok_ids_step = torch.cat([mi[13] for mi in micro_inputs], dim=0)
                    e_step_all = LEX.embed(tok_ids_step, model.embed.weight.detach(), model.surface_rows)

            LEX.begin_step_embed_grad(model.embed.weight, model.surface_rows, n_micro=n_micro)
            micro_inputs = prep_ws.resolve_doc_slices(micro_inputs)
            try:
                for m_i, (
                    ids_1d, cu, mx, tgt_1d, w_m, a_mask_m, conj_m,
                    idx2, w2_sel, tgt2_pre, idx3, w3_sel, tgt3_pre, _tok_m,
                ) in enumerate(micro_inputs):
                    is_last = (m_i == n_micro - 1)
                    h = model.hidden(ids_1d, cu, mx)
                    if head_drop_cur > 0.0 and model.training:
                        h = F.dropout(h, p=head_drop_cur, training=True)
                    do_m2 = bool(mtp_active and lam2_cur > 0.0 and idx2 is not None and idx2.numel() > 0)
                    do_m3 = bool(mtp_active and lam3_cur > 0.0 and idx3 is not None and idx3.numel() > 0)
                    if do_m2 or do_m3:
                        h_for_ce, h2_in, h3_in = MK.MTPForkGather.apply(
                            h, idx2 if do_m2 else None, idx3 if do_m3 else None, True
                        )
                    else:
                        h_for_ce, h2_in, h3_in = h, None, None

                    loss_m = CK.FusedDenseBF16CE.apply(
                        h_for_ce, opt.head_act, tgt_1d, w_m, a_mask_m,
                        w_stats, (w_work if m_i == 0 else None), 1.0, ce_ws,
                        (opt.g_head_sh if is_last else None),
                        (head_works if is_last else None),
                        None, conj_m, beta_conj_cur, True, 0.0,
                        (m_i > 0), is_last, True, 0, True,
                    )

                    if do_m2 and do_m3:
                        e_all = e_step_all[m_i * emb_stride_step : (m_i + 1) * emb_stride_step]
                        m2 = idx2.numel()
                        m3 = idx3.numel()
                        mtp_comm = (
                            (mtp_flat_buf, mtp_works, getattr(opt, "pg_ctrl", None))
                            if (is_last and world > 1 and dist.get_backend() != "gloo")
                            else None
                        )
                        z2, z3 = MK.horizon_heads_dual_forward(
                            mtp_mod, h2_in, h3_in, e_all[:m2], e_all[m2 : m2 + m3], e_all[m2 + m3 : m2 + 2 * m3], mtp_comm
                        )
                        loss_mtp = CK.FusedBatchedMTPDenseBF16CE.apply(
                            z2, z3, W_det, tgt2_pre, tgt3_pre, w2_sel, w3_sel, w_stats,
                            lam2_cur, lam3_cur, 8.0, mtp_ws, True, True,
                        )
                        torch.autograd.backward((loss_m, loss_mtp), ce_ws.one_pair)
                    else:
                        torch.autograd.backward((loss_m,), ce_ws.one_single)
            finally:
                LEX.finish_step_embed_grad()

            loss_step, args_nll_t = ce_ws.read_and_reset_step_stats()
            mtp_work = mtp_works[0] if mtp_works else None
            if mtp_work is None and mtp_active and world > 1:
                mtp_work = dist.all_reduce(mtp_flat_buf, op=dist.ReduceOp.AVG, async_op=True)
            opt.step(lr_cur, adam_lr_cur, ce_ws.gW_fp32_pad, head_works, mom_cd_frac=mom_cd_cur, batch_mult=batch_mult, fball_radius_scale=1.0)
            if mtp_active:
                if mtp_work is not None:
                    mtp_work.wait()
                if lr_cur > 0.0:
                    mtp_lr = peak_mtp_lr * (lr_cur / max(1e-12, peak_lr))
                    fused_mtp_opt.clip_and_step(mtp_lr, zero_grad_after_step=True)
                    dirty[0] = False
            stats_g = torch.stack([loss_step, args_nll_t])
            if world > 1:
                dist.all_reduce(stats_g, op=dist.ReduceOp.AVG)
            return float(stats_g[0].item()), float(stats_g[1].item())

        _alloc_mode_ws("stock")
        warm_n = 1 if smoke_mode else (2 if cpu_test_geom else 20)
        ld_warm = loader_cls(stream, B, rank, world, 202607, start_step=0, pin=(device.type == "cuda"))
        try:
            ib0, cb0 = _next_batch(ld_warm)
            _step_12b(ib0, cb0, step_1idx=1, mode="stock", zero_lr=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            del ib0, cb0
            model.init_weights(1337)
            LEX.zero_non_owner_(model.embed.weight.data, sr_12b)
            LEX.zero_non_owner_(model.lm_head.weight.data, sr_12b)
            if hasattr(model, "mark_weights_dirty"):
                model.mark_weights_dirty()
            mtp_mod.init_weights(1337)
            opt = OZ.ShardedInklingMuonH(
                model, rank=rank, world=world, horizon_b2=True,
                mom_warm_steps=min(200, max(2, LIVE_1P2B_TOTAL_STEPS // 20)),
                emb_wd=0.04, muon_wd=0.0, head_wd=0.0, head_row_eq=0.15,
            )
            mtp_opt = torch.optim.AdamW(
                mtp_params, lr=0.0, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.01, fused=(device.type == "cuda")
            )
            fused_mtp_opt = MK.FusedMTPAdamW(mtp_mod, mtp_params, mtp_flat_buf, mtp_opt)

            for s_w in range(1, warm_n + 1):
                ib, cb = _next_batch(ld_warm)
                _step_12b(ib, cb, step_1idx=s_w, mode="stock", zero_lr=False)
                del ib, cb
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        finally:
            ld_warm.stop()

        snap_base = _snapshot_cpu(model, opt, mtp_mod, mtp_opt, fused_mtp_opt=None)
        _alloc_mode_ws("gen17")
        ld_c17 = loader_cls(stream, B, rank, world, 202607, start_step=warm_n, pin=(device.type == "cuda"))
        try:
            ib_c, cb_c = _next_batch(ld_c17)
            _step_12b(ib_c, cb_c, step_1idx=LIVE_STEP_60PCT, mode="gen17", zero_lr=True)
            _step_12b(ib_c, cb_c, step_1idx=LIVE_STEP_70PCT, mode="gen17", zero_lr=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            del ib_c, cb_c
        finally:
            ld_c17.stop()

        def _wall_ok(min_rem_s: float) -> bool:
            flag = torch.tensor(
                [1 if (rank == 0 and (hard_wall_s - (time.perf_counter() - t_proc0)) >= min_rem_s) else 0],
                dtype=torch.int32,
                device=device,
            )
            if world > 1:
                dist.broadcast(flag, src=0)
            return bool(flag.item())

        def _run_arm(arm_name: str, mode: str, base_step: int, n_steps: int, warm_cut: int, data_off: int) -> dict:
            _alloc_mode_ws(mode)
            _restore_cpu(
                snap_base, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device,
                fused_mtp_opt=(fused_mtp_opt if mode in ("gen17", "p3_v15") else None),
            )
            gc.collect()
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            ld = loader_cls(stream, B, rank, world, 202607, start_step=data_off, pin=(device.type == "cuda"))
            losses = []
            anlls = []
            step_ms = []
            try:
                for k_i in range(n_steps):
                    ib, cb = _next_batch(ld)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    t0 = time.perf_counter()
                    ls, an = _step_12b(ib, cb, step_1idx=base_step + k_i, mode=mode, zero_lr=False)
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    t_max = torch.tensor([dt_ms], dtype=torch.float64, device=device)
                    if world > 1:
                        dist.all_reduce(t_max, op=dist.ReduceOp.MAX)
                    losses.append(ls)
                    anlls.append(an)
                    ms_val = float(t_max.item())
                    step_ms.append(ms_val)
                    if rank == 0 and (k_i == 0 or (k_i + 1) % 10 == 0 or (k_i + 1) == n_steps):
                        try:
                            print(
                                "A7_ABBA_STEP",
                                json.dumps(
                                    {
                                        "arm": arm_name,
                                        "k": k_i + 1,
                                        "step": base_step + k_i,
                                        "loss": round(ls, 6),
                                        "anll": round(an, 6),
                                        "ms": round(ms_val, 2),
                                    }
                                ),
                                flush=True,
                            )
                        except BaseException:
                            traceback.print_exc()
                    del ib, cb
            finally:
                ld.stop()

            alloc_ranks, rsv_ranks = _gather_rank_mem_gib(device, world)
            timed = step_ms[warm_cut:] if len(step_ms) > warm_cut else step_ms
            res = {
                "arm": arm_name,
                "mode": mode,
                "base_step": base_step,
                "n_steps": n_steps,
                "timed_steps": summarize_ms(timed),
                "step1_loss": round(losses[0], 6) if losses else 0.0,
                "final_loss": round(losses[-1], 6) if losses else 0.0,
                "losses": losses,
                "anlls": anlls,
                "peak_alloc_gib_max": max(alloc_ranks),
                "peak_reserved_gib_max": max(rsv_ranks),
                "per_rank_alloc_gib": alloc_ranks,
                "per_rank_reserved_gib": rsv_ranks,
                "all_ranks_under_72gib": all(x <= RESERVED_CAP_GIB for x in rsv_ranks),
            }
            if rank == 0:
                try:
                    print(
                        "A7_LIVE12B_ARM",
                        arm_name,
                        {k: v for k, v in res.items() if k not in ("losses", "anlls")},
                        flush=True,
                    )
                except BaseException:
                    traceback.print_exc()
            return res

        def _rms_diff(xs: list[float], ys: list[float]) -> float:
            if not xs:
                return 0.0
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(xs, ys)) / float(len(xs)))

        def _summarize_abba(arms: dict[str, dict], tag: str) -> dict:
            off_med = 0.5 * (arms["OFF_0"]["timed_steps"]["median"] + arms["OFF_1"]["timed_steps"]["median"])
            on_med = 0.5 * (arms["GEN17_0"]["timed_steps"]["median"] + arms["GEN17_1"]["timed_steps"]["median"])
            rerun_off = max(abs(a - b) for a, b in zip(arms["OFF_0"]["losses"], arms["OFF_1"]["losses"]))
            rerun_on = max(abs(a - b) for a, b in zip(arms["GEN17_0"]["losses"], arms["GEN17_1"]["losses"]))
            rerun_off_rms = _rms_diff(arms["OFF_0"]["losses"], arms["OFF_1"]["losses"])
            rerun_on_rms = _rms_diff(arms["GEN17_0"]["losses"], arms["GEN17_1"]["losses"])
            cross_pairs = {}
            cross_rms_pairs = {}
            final_dloss_pairs = {}
            for kx in ("GEN17_0", "GEN17_1"):
                for ky in ("OFF_0", "OFF_1"):
                    pk = f"{kx}_vs_{ky}"
                    cross_pairs[pk] = max(abs(a - b) for a, b in zip(arms[kx]["losses"], arms[ky]["losses"]))
                    cross_rms_pairs[pk] = _rms_diff(arms[kx]["losses"], arms[ky]["losses"])
                    final_dloss_pairs[pk] = abs(arms[kx]["losses"][-1] - arms[ky]["losses"][-1])
            step1_dl = abs(arms["GEN17_0"]["losses"][0] - arms["OFF_0"]["losses"][0])
            off_rsv = max(arms["OFF_0"]["peak_reserved_gib_max"], arms["OFF_1"]["peak_reserved_gib_max"])
            on_rsv = max(arms["GEN17_0"]["peak_reserved_gib_max"], arms["GEN17_1"]["peak_reserved_gib_max"])
            off_alloc = max(arms["OFF_0"]["peak_alloc_gib_max"], arms["OFF_1"]["peak_alloc_gib_max"])
            on_alloc = max(arms["GEN17_0"]["peak_alloc_gib_max"], arms["GEN17_1"]["peak_alloc_gib_max"])
            per_rank_rsv_off = [
                round(max(a, b), 3)
                for a, b in zip(arms["OFF_0"]["per_rank_reserved_gib"], arms["OFF_1"]["per_rank_reserved_gib"])
            ]
            per_rank_rsv_on = [
                round(max(a, b), 3)
                for a, b in zip(arms["GEN17_0"]["per_rank_reserved_gib"], arms["GEN17_1"]["per_rank_reserved_gib"])
            ]
            per_rank_alloc_off = [
                round(max(a, b), 3)
                for a, b in zip(arms["OFF_0"]["per_rank_alloc_gib"], arms["OFF_1"]["per_rank_alloc_gib"])
            ]
            per_rank_alloc_on = [
                round(max(a, b), 3)
                for a, b in zip(arms["GEN17_0"]["per_rank_alloc_gib"], arms["GEN17_1"]["per_rank_alloc_gib"])
            ]
            return {
                "regime": tag,
                "arm_medians_ms": {
                    k: round(arms[k]["timed_steps"]["median"], 3) for k in ("OFF_0", "GEN17_0", "GEN17_1", "OFF_1")
                },
                "off_median_ms": round(off_med, 3),
                "gen17_median_ms": round(on_med, 3),
                "delta_ms": round(on_med - off_med, 3),
                "speedup_x": round(off_med / max(1e-9, on_med), 5),
                "off_peak_reserved_gib": round(off_rsv, 3),
                "gen17_peak_reserved_gib": round(on_rsv, 3),
                "delta_reserved_gib": round(on_rsv - off_rsv, 3),
                "per_rank_reserved_gib_off": per_rank_rsv_off,
                "per_rank_reserved_gib_gen17": per_rank_rsv_on,
                "off_peak_alloc_gib": round(off_alloc, 3),
                "gen17_peak_alloc_gib": round(on_alloc, 3),
                "delta_alloc_gib": round(on_alloc - off_alloc, 3),
                "per_rank_alloc_gib_off": per_rank_alloc_off,
                "per_rank_alloc_gib_gen17": per_rank_alloc_on,
                "step1_abs_dloss": round(step1_dl, 8),
                "rerun_off_max_dloss": round(rerun_off, 8),
                "rerun_off_rms_dloss": round(rerun_off_rms, 8),
                "rerun_gen17_max_dloss": round(rerun_on, 8),
                "rerun_gen17_rms_dloss": round(rerun_on_rms, 8),
                "cross_max_dloss": round(max(cross_pairs.values()), 8),
                "cross_pairs_max_dloss": {k: round(v, 8) for k, v in cross_pairs.items()},
                "cross_pairs_rms_dloss": {k: round(v, 8) for k, v in cross_rms_pairs.items()},
                "final_step_dloss_pairs": {k: round(v, 8) for k, v in final_dloss_pairs.items()},
            }

        report: dict = {
            "smoke_mode": smoke_mode,
            "geometry": {
                "L": L,
                "D": D,
                "I": I,
                "H": H,
                "KV": KV,
                "hd": hd,
                "T": T,
                "B": B,
                "micro": micro,
                "n_micro": n_micro,
                "N_micro": N_micro,
                "ce_chunk": ce_chunk,
                "mtp_cap_micro": mtp_cap_micro,
            },
            "gd_a2_kernel_set": inkling_attn_fused.KERNEL_SET,
            "gd_a2_flags": {
                "GL_FWD": bool(inkling_attn_fused.InklingAttnFused.GL_FWD),
                "GL_HD128": bool(inkling_attn_fused.InklingAttnFused.GL_HD128),
                "GL_FWD_A2": bool(inkling_attn_fused.InklingAttnFused.GL_FWD_A2),
                "GL_DQ128": bool(inkling_attn_fused.InklingAttnFused.GL_DQ128),
                "GL_DKV_A2": bool(inkling_attn_fused.InklingAttnFused.GL_DKV_A2),
            },
            "a4_live_config": a4_cfg,
            "sac_full_visits_warmup": int(sr43_sac_ckpt.SAC_STATS["sac_full_visits"]),
        }

        def _run_late_swa_pema_hbm_check(n_steps_hbm: int, data_off_hbm: int) -> dict:
            _restore_cpu(snap_base, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device, fused_mtp_opt=None)
            opt.update_swa(include_late=True)
            opt.update_ema(pema_gamma=2.50)
            snap_swa = _snapshot_cpu(model, opt, mtp_mod, mtp_opt, fused_mtp_opt=None)

            def _run_swa_arm(arm_name: str, mode: str) -> dict:
                _alloc_mode_ws(mode)
                _restore_cpu(
                    snap_swa, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device,
                    fused_mtp_opt=(fused_mtp_opt if mode == "gen17" else None),
                )
                opt.update_swa(include_late=True)
                opt.update_ema(pema_gamma=2.50)
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                ld_l = loader_cls(stream, B, rank, world, 202607, start_step=data_off_hbm, pin=(device.type == "cuda"))
                ls_l = []
                try:
                    for k_i in range(n_steps_hbm):
                        ib, cb = _next_batch(ld_l)
                        lv, _ = _step_12b(ib, cb, step_1idx=LIVE_STEP_88PCT + k_i, mode=mode, zero_lr=False)
                        opt.update_swa(include_late=True)
                        opt.update_ema(pema_gamma=2.50)
                        ls_l.append(lv)
                        del ib, cb
                finally:
                    ld_l.stop()
                alloc_r, rsv_r = _gather_rank_mem_gib(device, world)
                return {
                    "arm": arm_name,
                    "losses": ls_l,
                    "peak_alloc_gib_max": max(alloc_r),
                    "peak_reserved_gib_max": max(rsv_r),
                    "per_rank_alloc_gib": alloc_r,
                    "per_rank_reserved_gib": rsv_r,
                    "all_ranks_under_72gib": all(x <= RESERVED_CAP_GIB for x in rsv_r),
                }

            swa_off = _run_swa_arm("S53000_SWA_PEMA_OFF", "stock")
            swa_on = _run_swa_arm("S53000_SWA_PEMA_GEN17", "gen17")
            del snap_swa
            return {
                "step_1idx": LIVE_STEP_88PCT,
                "n_steps": n_steps_hbm,
                "max_abs_dloss": round(max(abs(a - b) for a, b in zip(swa_off["losses"], swa_on["losses"])), 8),
                "off_peak_reserved_gib": swa_off["peak_reserved_gib_max"],
                "gen17_peak_reserved_gib": swa_on["peak_reserved_gib_max"],
                "delta_reserved_gib": round(swa_on["peak_reserved_gib_max"] - swa_off["peak_reserved_gib_max"], 3),
                "per_rank_reserved_gib_off": swa_off["per_rank_reserved_gib"],
                "per_rank_reserved_gib_gen17": swa_on["per_rank_reserved_gib"],
                "off_peak_alloc_gib": swa_off["peak_alloc_gib_max"],
                "gen17_peak_alloc_gib": swa_on["peak_alloc_gib_max"],
                "all_ranks_under_72gib_gen17": swa_on["all_ranks_under_72gib"],
            }

        if smoke_mode:
            s70_off = _run_arm("SMOKE70_OFF", "stock", LIVE_STEP_70PCT, n_steps=2, warm_cut=1, data_off=20)
            s70_on = _run_arm("SMOKE70_GEN17", "gen17", LIVE_STEP_70PCT, n_steps=2, warm_cut=1, data_off=20)
            report["smoke_step41980_70pct"] = {
                "step1_abs_dloss": round(abs(s70_off["losses"][0] - s70_on["losses"][0]), 8),
                "max_abs_dloss": round(max(abs(a - b) for a, b in zip(s70_off["losses"], s70_on["losses"])), 8),
                "max_abs_danll": round(max(abs(a - b) for a, b in zip(s70_off["anlls"], s70_on["anlls"])), 8),
            }
            smoke_arms = {"SMOKE70_OFF": s70_off, "SMOKE70_GEN17": s70_on}
            if _wall_ok(10.0 if cpu_test_geom else 80.0):
                s60_off = _run_arm("SMOKE60_OFF", "stock", LIVE_STEP_60PCT, n_steps=2, warm_cut=1, data_off=30)
                s60_on = _run_arm("SMOKE60_GEN17", "gen17", LIVE_STEP_60PCT, n_steps=2, warm_cut=1, data_off=30)
                report["smoke_step35983_60pct"] = {
                    "step1_abs_dloss": round(abs(s60_off["losses"][0] - s60_on["losses"][0]), 8),
                    "max_abs_dloss": round(max(abs(a - b) for a, b in zip(s60_off["losses"], s60_on["losses"])), 8),
                    "max_abs_danll": round(max(abs(a - b) for a, b in zip(s60_off["anlls"], s60_on["anlls"])), 8),
                }
                smoke_arms["SMOKE60_OFF"] = s60_off
                smoke_arms["SMOKE60_GEN17"] = s60_on
            if _wall_ok(8.0 if cpu_test_geom else 90.0):
                report["late_cooldown_step53000_swa_pema"] = _run_late_swa_pema_hbm_check(n_steps_hbm=1, data_off_hbm=40)
            report["smoke_arms"] = {
                k: {ak: av for ak, av in v.items() if ak not in ("losses", "anlls")} for k, v in smoke_arms.items()
            }
            report["gd_a2_gl_picks"] = list(getattr(inkling_attn_fused, "_GL_REPORT", []))
            return report

        n_ab = 3 if cpu_test_geom else 40
        wc_ab = 1 if cpu_test_geom else 10
        arms_70 = {}
        for arm_k, arm_m in (("OFF_0", "stock"), ("GEN17_0", "gen17"), ("GEN17_1", "gen17"), ("OFF_1", "stock")):
            arms_70[arm_k] = _run_arm(f"S41980_{arm_k}", arm_m, LIVE_STEP_70PCT, n_steps=n_ab, warm_cut=wc_ab, data_off=100)
        report["abba40_step41980_70pct_summary"] = _summarize_abba(arms_70, "step41980_70pct_mtp_off")
        report["abba40_step41980_70pct_arms"] = {
            k: {ak: av for ak, av in v.items() if ak not in ("losses", "anlls")} for k, v in arms_70.items()
        }

        ld_sw = loader_cls(stream, B, rank, world, 202607, start_step=100, pin=(device.type == "cuda"))
        try:
            b0, b1, b2 = _next_batch(ld_sw), _next_batch(ld_sw), _next_batch(ld_sw)
            _alloc_mode_ws("stock")
            _restore_cpu(snap_base, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device, fused_mtp_opt=None)
            l_sw0, _ = _step_12b(b0[0], b0[1], step_1idx=LIVE_STEP_70PCT, mode="stock")
            sn0 = _snapshot_cpu(model, opt, mtp_mod, mtp_opt, fused_mtp_opt=None)
            _alloc_mode_ws("gen17")
            _restore_cpu(sn0, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device, fused_mtp_opt=fused_mtp_opt)
            l_sw1, _ = _step_12b(b1[0], b1[1], step_1idx=LIVE_STEP_70PCT + 1, mode="gen17")
            sn1 = _snapshot_cpu(model, opt, mtp_mod, mtp_opt, fused_mtp_opt=fused_mtp_opt)
            _alloc_mode_ws("stock")
            _restore_cpu(sn1, model, opt, mtp_mod, mtp_opt, mtp_flat_buf, device, fused_mtp_opt=None)
            l_sw2, _ = _step_12b(b2[0], b2[1], step_1idx=LIVE_STEP_70PCT + 2, mode="stock")
            del b0, b1, b2
        finally:
            ld_sw.stop()
        sw_seq = [l_sw0, l_sw1, l_sw2]
        ref_seq = arms_70["OFF_0"]["losses"][:3]
        report["hotswap_step41980"] = {
            "hotswap_losses": [round(x, 6) for x in sw_seq],
            "off0_losses": [round(x, 6) for x in ref_seq],
            "max_abs_dloss_vs_off0": round(max(abs(a - b) for a, b in zip(sw_seq, ref_seq)), 8),
        }

        if _wall_ok(10.0 if cpu_test_geom else 900.0):
            arms_60 = {}
            for arm_k, arm_m in (("OFF_0", "stock"), ("GEN17_0", "gen17"), ("GEN17_1", "gen17"), ("OFF_1", "stock")):
                arms_60[arm_k] = _run_arm(f"S35983_{arm_k}", arm_m, LIVE_STEP_60PCT, n_steps=n_ab, warm_cut=wc_ab, data_off=200)
            p3_60 = _run_arm("S35983_P3_V15_ONLY", "p3_v15", LIVE_STEP_60PCT, n_steps=n_ab, warm_cut=wc_ab, data_off=200)
            report["abba40_step35983_60pct_summary"] = _summarize_abba(arms_60, "step35983_60pct_mtp_on")
            report["abba40_step35983_60pct_arms"] = {
                k: {ak: av for ak, av in v.items() if ak not in ("losses", "anlls")} for k, v in arms_60.items()
            }
            report["abba40_step35983_60pct_p3_v15_only"] = {
                ak: av for ak, av in p3_60.items() if ak not in ("losses", "anlls")
            }
        if _wall_ok(8.0 if cpu_test_geom else 180.0):
            report["late_cooldown_step53000_swa_pema"] = _run_late_swa_pema_hbm_check(
                n_steps_hbm=(2 if cpu_test_geom else 3), data_off_hbm=300
            )
        report["gd_a2_gl_picks"] = list(getattr(inkling_attn_fused, "_GL_REPORT", []))
        return report
    finally:
        ws_holder.clear()
        M.LEX = LEX
        OZ.LEX = LEX
        restore_from_stripped_sac_full(M, saved_sac)
        reset_a4_to_stock()
        inkling_attn_fused.set_kernel_set("gd_g1")
        M._InklingTritonAttn = inkling_attn_fused.ACTIVE_ATTN_CLS
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
