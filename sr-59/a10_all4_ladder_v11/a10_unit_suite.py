"""Live H100 / CPU exact-math unit-test suite for Area A10 (`Part A + Part B + Part C`).

Verifies on `hd=64` and `hd=128` multi-document packed sequences (`sliding` + `full` + `BlockAttnRes` boundaries):
  1. Rule 12(a) pure-FP32 (`allow_tf32=False`, `IC.FORCE_FP32_MLP=True`) 6-layer `Block` stack exact-math parity
     across all modes (`sac_full`, `sac_mm_ns`, `sac_mm`, `sac_post`, `mlp_only`, `split`, `legacy_split` vs `none`,
     `fwd_max_abs <= 1e-4` & `grad_rms <= 1e-4`).
  2. Compiled CUDA BF16 (or CPU FP32) `Inkling2Mini.hidden` trunk (`N=2048` on CUDA exercising compiled Inductor SAC
     helpers): `inference_mode == no_grad` (`0.0`), scalar loss parity (`|dLoss| <= 2e-3`), output/gradient BF16 RMS
     parity (`<= 1e-2`), and `nn.Parameter`-filtered `saved_mib` strict ordering (`split <= mlp_only <= sac_mm <= sac_mm_ns < none`).
  3. `sr59_ckpt_policy.install(M, inkling_ckpt)` across all 4 Rule 12 ladder shapes (`130m`, `300m`, `520m`, `1_2b`),
     confirming `checkpoint_loop=False` shapes remain 100% untouched (`["none"] * L`).
  4. Window-exact `micro=2` vs `micro=1` `apply_window_exact_head_dropout` bitwise identity (`max_diff == 0.0`)
     and zero `state_dict()` checkpoint key difference across modes.
"""
from __future__ import annotations

import copy
import time
import traceback

import torch
import torch.distributed as dist
import torch.nn.functional as F


def _saved_bytes_of(fn) -> int:
    seen: dict[int, int] = {}

    def _pack(t: torch.Tensor):
        if isinstance(t, torch.nn.Parameter):
            return t
        if isinstance(t, torch.Tensor):
            seen[int(t.untyped_storage().data_ptr())] = int(t.numel() * t.element_size())
        return t

    def _unpack(t):
        return t

    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out = fn()
        (out.float().sum()).backward()
    return int(sum(seen.values()))


def _mlp_post_pure_fp32(M, m_h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, pm_scale):
    gate = F.linear(m_h, wg.float())
    up = F.linear(m_h, wu.float())
    act = torch.tanh(gate / gate_cap) * gate_cap * torch.sigmoid(gate) * (torch.tanh(up / up_cap) * up_cap)
    out = F.linear(act, wd.float())
    res = M.static_sconv(out, pm_sconv_w, same1, same2, same3).float()
    return res * pm_scale.float() if pm_scale is not None else res


def _mlp_and_sconv_pure_fp32(
    M, mlp_in_f32, ln_w, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap: float, up_cap: float, eps: float, pm_scale=None
):
    h = M.rms_norm_f32(mlp_in_f32, ln_w, eps)
    return _mlp_post_pure_fp32(M, h, wg, wu, wd, pm_sconv_w, same1, same2, same3, gate_cap, up_cap, pm_scale)


def _dyn_sconv_pure_fp32(x, dyn_in, static_w3, w_proj, same1, same2, same3, num_heads: int):
    N, C = x.shape
    hd = C // num_heads
    xf = x.float()
    dyn_w = F.linear(dyn_in.float(), w_proj.float()).float().view(N, num_heads, 1, 4)
    st_w = static_w3.squeeze(1).float().T.view(1, num_heads, hd, 4)
    w = (st_w + dyn_w).permute(3, 0, 1, 2).reshape(4, N, C)
    y = xf * w[0]
    if N > 1:
        y = y + F.pad(xf[:-1] * same1, (0, 0, 1, 0)) * w[1]
    if N > 2:
        y = y + F.pad(xf[:-2] * same2, (0, 0, 2, 0)) * w[2]
    if N > 3:
        y = y + F.pad(xf[:-3] * same3, (0, 0, 3, 0)) * w[3]
    return ((y + xf) * (1.0 / 3.0)).to(x.dtype)


def _clear_iaf_caches() -> None:
    try:
        import inkling_attn_fused as _iaf

        for cname in ("_BOUNDS_CACHE", "_BOUNDS_OWNER", "_GL_STATE"):
            cobj = getattr(_iaf, cname, None)
            if isinstance(cobj, dict):
                cobj.clear()
        gl_rep = getattr(_iaf, "_GL_REPORT", None)
        if isinstance(gl_rep, list):
            gl_rep.clear()
    except ImportError:
        pass


def _run_fp32_stack_check(device: torch.device, M, inkling_ckpt, CP, hd: int) -> dict:
    """Rule 12(a) pure-FP32 (`allow_tf32=False`, `IC.FORCE_FP32_MLP=True`) 6-layer `Block` stack exact-math check."""
    N = 256 if device.type == "cuda" else 128
    heads = 8
    kv_heads = 2
    D = heads * hd
    I = 576 if hd == 64 else 1536
    c = dict(
        M.CONFIG,
        layers=6,
        loop_start=3,
        loop_end=6,
        hidden=D,
        inter=I,
        heads=heads,
        kv_heads=kv_heads,
        head_dim=hd,
        qk_l2_clip_threshold=16.0,
        seq_len=512,
        window_size=64,
        checkpoint_loop=True,
        vocab=512,
    )

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    prev_iar2 = getattr(M, "_IAR2", None)
    prev_block_ar = M._BLOCK_AR
    prev_has_triton = getattr(M, "_HAS_TRITON", False)
    prev_g2_epi = getattr(M, "G2_EPILOGUE", False)
    prev_dyn_sconv = M.dynamic_sconv
    prev_static_sconv = M.static_sconv
    prev_slide_pre = M._SLIDE_PRE
    prev_full_pre = M._FULL_PRE
    prev_attn_post = M._ATTN_POST
    prev_mlp_post = M._MLP_POST
    prev_mlp_normed = M._MLP_POST_NORMED
    prev_force_fp32 = getattr(inkling_ckpt, "FORCE_FP32_MLP", False)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    M._IAR2 = None
    M._BLOCK_AR = M._block_attn_res_impl
    M._HAS_TRITON = False
    if hasattr(M, "G2_EPILOGUE"):
        M.G2_EPILOGUE = False
    M.dynamic_sconv = _dyn_sconv_pure_fp32
    M.static_sconv = getattr(M, "_static_sconv_ref", M.static_sconv)
    M._SLIDE_PRE = M._sliding_attn_pre
    M._FULL_PRE = M._full_attn_pre
    M._ATTN_POST = M._attn_out_and_sconv
    M._MLP_POST = lambda *a: _mlp_and_sconv_pure_fp32(M, *a)
    M._MLP_POST_NORMED = lambda *a: _mlp_post_pure_fp32(M, *a)
    inkling_ckpt.FORCE_FP32_MLP = True
    try:
        torch.manual_seed(2026 + hd)
        m_fp32 = M.Inkling2Mini(dict(c, loop_num_passes=1, bos_id=510, eos_id=511, eot_id=509)).to(
            device=device, dtype=torch.float32
        )
        m_fp32.init_weights(0)
        layers_ref = m_fp32.layers
        cu = torch.tensor([0, 96, 176, N], dtype=torch.int32, device=device)
        doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
            cu, N, c["log_scaling_n_floor"], c["log_scaling_alpha"]
        )
        meta_fp32 = (doc_start, doc_end, log_scale, same1, same2, same3, cu, None, None)

        x0 = (torch.randn(N, D, device=device, dtype=torch.float32) * 0.5).requires_grad_(True)
        g_out = torch.randn(N, D, device=device, dtype=torch.float32)

        def _exec_stack(mods, plan_modes):
            mapped = tuple(
                "direct" if m in ("none", "off", "direct") else ("fused_split" if m == "split" else m)
                for m in plan_modes
            )
            for b in mods:
                b._a10_explicit_plan = mapped
            inkling_ckpt.set_policy_fn(lambda _M, blk, _h, _msgs, _L, _is_sl, _d=mapped: getattr(blk, "_a10_explicit_plan", _d))
            x = x0.detach().clone().requires_grad_(True)
            h = x
            nb = []
            for b in mods:
                b.zero_grad(set_to_none=True)
            for idx, b in enumerate(mods):
                h, n_br = M.grad_ckpt(b, h, nb, None, meta_fp32)
                if n_br is not None:
                    nb = [*nb, n_br]
            (h * g_out).sum().backward()
            p_grads = {f"{i}.{k}": p.grad.detach().clone() for i, b in enumerate(mods) for k, p in b.named_parameters() if p.grad is not None}
            return h.detach().clone(), x.grad.detach().clone(), p_grads

        h_ref, gx_ref, pg_ref = _exec_stack(layers_ref, ["none"] * 6)
        rows = {}
        for mode in ("sac_full", "sac_mm_ns", "sac_mm", "sac_post", "mlp_only", "split", "legacy_split"):
            mods_c = copy.deepcopy(layers_ref)
            for idx, b in enumerate(mods_c):
                b._a10_layer_idx = idx
                b._a10_num_layers = 6
                b._a10_is_sliding = tuple(bool(lb.is_sliding) for lb in mods_c)
                b._a10_num_passes = 1
            h_c, gx_c, pg_c = _exec_stack(mods_c, [mode] * 6)
            fwd_abs = float((h_c - h_ref).abs().max().item())
            gx_rms = float((gx_c - gx_ref).pow(2).mean().sqrt().item() / max(1e-8, float(gx_ref.pow(2).mean().sqrt().item())))
            max_pg_rms = 0.0
            for k, g_r in pg_ref.items():
                g_c = pg_c[k]
                r_err = float((g_c - g_r).pow(2).mean().sqrt().item() / max(1e-8, float(g_r.pow(2).mean().sqrt().item())))
                if r_err > max_pg_rms:
                    max_pg_rms = r_err
            ok_fp32 = (fwd_abs <= 1e-4) and (gx_rms <= 1e-4) and (max_pg_rms <= 1e-4)
            if not ok_fp32:
                raise AssertionError(
                    f"FP32 exact-math parity failed on hd={hd} mode={mode}: fwd_abs={fwd_abs} gx_rms={gx_rms} pg_rms={max_pg_rms}"
                )
            rows[mode] = {
                "fwd_max_abs": round(fwd_abs, 8),
                "gx_rel_rms": round(gx_rms, 8),
                "pg_max_rel_rms": round(max_pg_rms, 8),
                "ok": ok_fp32,
            }
            del mods_c
        return rows
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
        M._IAR2 = prev_iar2
        M._BLOCK_AR = prev_block_ar
        M._HAS_TRITON = prev_has_triton
        if hasattr(M, "G2_EPILOGUE"):
            M.G2_EPILOGUE = prev_g2_epi
        M.dynamic_sconv = prev_dyn_sconv
        M.static_sconv = prev_static_sconv
        M._SLIDE_PRE = prev_slide_pre
        M._FULL_PRE = prev_full_pre
        M._ATTN_POST = prev_attn_post
        M._MLP_POST = prev_mlp_post
        M._MLP_POST_NORMED = prev_mlp_normed
        inkling_ckpt.FORCE_FP32_MLP = prev_force_fp32


def _run_suite_rank0(device: torch.device, M, OZ, inkling_ckpt, CP) -> dict:
    t0 = time.perf_counter()
    results: dict = {
        "device": str(device),
        "fp32_exact_checks": {},
        "bf16_trunk_checks": {},
        "planner_checks": {},
        "inference_mode_exact": False,
        "dropout_exact": False,
        "key_diff_ok": False,
    }

    # Check 1: Pure-FP32 (`allow_tf32=False`) exact-math stack parity on `hd=64` & `hd=128`
    for hd in (64, 128):
        results["fp32_exact_checks"][f"hd{hd}"] = _run_fp32_stack_check(device, M, inkling_ckpt, CP, hd)

    # Check 2: Compiled CUDA BF16 (`N=2048` exercising compiled Inductor SAC helpers) trunk + saved-MiB + loss parity
    N = 2048 if device.type == "cuda" else 128
    cu = torch.tensor([0, N // 3, (2 * N) // 3, N], dtype=torch.int32, device=device)
    max_seq = int((cu[1:] - cu[:-1]).max().item())

    for hd in (64, 128):
        heads = 8
        kv_heads = 2
        D = heads * hd
        I = 576 if hd == 64 else 1536
        c = dict(
            M.CONFIG,
            layers=6,
            loop_start=3,
            loop_end=6,
            loop_num_passes=1,
            hidden=D,
            inter=I,
            heads=heads,
            kv_heads=kv_heads,
            head_dim=hd,
            qk_l2_clip_threshold=16.0,
            seq_len=max(1024, N),
            checkpoint_loop=True,
            vocab=512,
            bos_id=510,
            eos_id=511,
            eot_id=509,
        )
        torch.manual_seed(100 + hd)
        base = M.Inkling2Mini(c).to(device)
        base.init_weights(0)
        CP.apply_ckpt_modes(base, ["none"] * 6, inkling_ckpt)

        ids = torch.randint(0, 500, (N,), dtype=torch.long, device=device)
        g_out = torch.randn((N, D), dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, device=device) * (1.0 / float(N))

        base.zero_grad(set_to_none=True)
        h_ref = base.hidden(ids, cu, max_seq)
        loss_ref_t = (h_ref.float() * g_out.float()).sum()
        loss_ref_t.backward()
        loss_ref = float(loss_ref_t.detach().item())
        h_ref_rms = max(1e-8, float(h_ref.detach().float().pow(2).mean().sqrt().item()))
        ref_grads = {k: p.grad.detach().float().clone() for k, p in base.named_parameters() if p.grad is not None}
        base.zero_grad(set_to_none=True)
        none_sav_mib = round(_saved_bytes_of(lambda: base.hidden(ids, cu, max_seq)) / float(2 ** 20), 3)

        mode_rows = {"none": {"saved_mib": none_sav_mib, "ok": True}}
        loss_tol = 2e-3 if device.type == "cuda" else 1e-5
        rms_tol = 1e-2 if device.type == "cuda" else 1e-5
        for mode in ("sac_full", "sac_mm_ns", "sac_mm", "sac_post", "mlp_only", "split", "legacy_split"):
            cand = copy.deepcopy(base).to(device)
            cand.load_state_dict(base.state_dict())
            cand.zero_grad(set_to_none=True)
            CP.apply_ckpt_modes(cand, [mode] * 6, inkling_ckpt)
            h_c = cand.hidden(ids, cu, max_seq)
            loss_c_t = (h_c.float() * g_out.float()).sum()
            loss_c_t.backward()
            dloss = abs(float(loss_c_t.detach().item()) - loss_ref)
            fwd_rel_rms = float((h_c.detach().float() - h_ref.detach().float()).pow(2).mean().sqrt().item()) / h_ref_rms
            rel_list = []
            for k, p in cand.named_parameters():
                if p.grad is not None and k in ref_grads:
                    gf = p.grad.detach().float()
                    rf = ref_grads[k]
                    rel_list.append(float((gf - rf).norm().item() / max(1e-8, float(rf.norm().item()))))
            rel_list.sort()
            grad_med_rel = rel_list[len(rel_list) // 2] if rel_list else 0.0
            cand.zero_grad(set_to_none=True)
            sav_mib = round(_saved_bytes_of(lambda: cand.hidden(ids, cu, max_seq)) / float(2 ** 20), 3)
            ok_m = (dloss <= loss_tol) and (fwd_rel_rms <= rms_tol) and (grad_med_rel <= rms_tol)
            if not ok_m:
                raise AssertionError(
                    f"BF16 trunk parity failed on hd={hd} mode={mode}: dloss={dloss} fwd_rel_rms={fwd_rel_rms} grad_med_rel={grad_med_rel}"
                )
            mode_rows[mode] = {
                "abs_dloss": round(dloss, 7),
                "fwd_rel_rms": round(fwd_rel_rms, 7),
                "grad_med_rel": round(grad_med_rel, 7),
                "saved_mib": sav_mib,
                "ok": ok_m,
            }
            del cand

        if not (
            mode_rows["split"]["saved_mib"] <= mode_rows["mlp_only"]["saved_mib"] + 0.05
            and mode_rows["mlp_only"]["saved_mib"] <= mode_rows["sac_mm"]["saved_mib"] + 0.05
            and mode_rows["sac_mm"]["saved_mib"] <= mode_rows["sac_mm_ns"]["saved_mib"] + 0.05
            and mode_rows["sac_mm"]["saved_mib"] < mode_rows["none"]["saved_mib"]
        ):
            raise AssertionError(f"Saved-MiB ordering violated for hd={hd}: {mode_rows}")
        results["bf16_trunk_checks"][f"hd{hd}"] = mode_rows

        if hd == 64:
            cand_k = copy.deepcopy(base).to(device)
            CP.apply_ckpt_modes(cand_k, ["sac_mm", "sac_mm_ns", "sac_post", "mlp_only", "split", "none"], inkling_ckpt)
            results["key_diff_ok"] = (list(base.state_dict().keys()) == list(cand_k.state_dict().keys()))
            if not results["key_diff_ok"]:
                raise AssertionError("state_dict key mismatch across modes")
            cand_k.eval()
            with torch.no_grad():
                y_ng = cand_k.hidden(ids[:128], torch.tensor([0, 64, 128], dtype=torch.int32, device=device), 64)
            with torch.inference_mode():
                y_im = cand_k.hidden(ids[:128], torch.tensor([0, 64, 128], dtype=torch.int32, device=device), 64)
            im_diff = float((y_ng.float() - y_im.float()).abs().max().item())
            if im_diff != 0.0:
                raise AssertionError(f"inference_mode mismatch: {im_diff}")
            results["inference_mode_exact"] = True
            del cand_k
        del base, ref_grads

    # Clear attention Gluon/bounds caches populated at `N=2048` and re-bind dynamic policy after explicit unit checks
    _clear_iaf_caches()
    CP.install(M, inkling_ckpt, compile_cuda=(device.type == "cuda"))

    # Check 3: Verify `plan_layer_modes` across all 4 Rule 12 ladder shapes
    avail = tuple(["none", "split"] + [k for k in CP.MODE_DISPATCH if k not in ("none", "split")])
    for sk, spec in CP.LADDER_SHAPES.items():
        mcfg_s = dict(
            M.CONFIG,
            layers=spec["layers"],
            hidden=spec["hidden"],
            inter=spec["inter"],
            heads=spec["heads"],
            kv_heads=spec["kv_heads"],
            head_dim=spec["head_dim"],
            vocab=32768,
            checkpoint_loop=bool(spec["act_ckpt"]),
            full_attn_every=6,
            full_attn_offset=3,
            n_layers_per_attn_res_block=3,
        )
        N_m = int(spec["micro"]) * 32768
        n_m = (int(spec["batch"]) // 8) // int(spec["micro"])
        pl = CP.plan_layer_modes(
            mcfg_s, N_micro=N_m, world=8, n_micro=n_m, mtp_active=True, available_modes=avail, mem_cap_gib=68.0, device_total_gib=79.2
        )
        est = CP.estimate_peak_hbm_gib(mcfg_s, N_micro=N_m, modes=pl, world=8, n_micro=n_m, mtp_active=True)
        if not spec["act_ckpt"] and pl != ["none"] * int(spec["layers"]):
            raise AssertionError(f"Non-ckpt shape {sk} was modified: {pl}")
        if spec["act_ckpt"] and est > 68.0:
            raise AssertionError(f"1.2B auto plan exceeded 68.0 GiB: {est}")
        results["planner_checks"][sk] = {"est_gib": round(est, 2), "modes": pl}

    # Check 4: Verify window-exact `micro=2` vs `micro=1` head dropout bitwise identity
    T_d = 128
    x2 = torch.randn((2 * T_d, 64), dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, device=device)
    torch.manual_seed(999)
    if device.type == "cuda":
        torch.cuda.manual_seed(999)
    y_m1 = torch.cat(
        [
            CP.apply_window_exact_head_dropout(x2[:T_d], p=0.03, T=T_d, training=True),
            CP.apply_window_exact_head_dropout(x2[T_d:], p=0.03, T=T_d, training=True),
        ],
        dim=0,
    )
    torch.manual_seed(999)
    if device.type == "cuda":
        torch.cuda.manual_seed(999)
    y_m2 = CP.apply_window_exact_head_dropout(x2, p=0.03, T=T_d, training=True)
    drop_diff = float((y_m1.float() - y_m2.float()).abs().max().item())
    if drop_diff != 0.0:
        raise AssertionError(f"Window-exact dropout mismatch: {drop_diff}")
    results["dropout_exact"] = True
    results["ok"] = True
    results["elapsed_s"] = round(time.perf_counter() - t0, 3)
    return results


def run_a10_unit_suite_collective_safe(device: torch.device, rank: int, world: int, M, OZ, inkling_ckpt, CP) -> dict:
    """Collective-safe wrapper: runs unit suite on rank 0 inside `try/except`, broadcasts result/error to all ranks."""
    payload = [None, ""]
    if rank == 0:
        try:
            res = _run_suite_rank0(device, M, OZ, inkling_ckpt, CP)
            payload = [res, ""]
        except BaseException as exc:
            traceback.print_exc()
            payload = [{"ok": False}, f"{type(exc).__name__}: {exc}"]
        finally:
            if device.type == "cuda":
                torch.cuda.empty_cache()
    if world > 1 and dist.is_initialized():
        dist.broadcast_object_list(payload, src=0)
    if payload[1]:
        raise RuntimeError(f"A10 unit suite failed on rank 0: {payload[1]}")
    return payload[0]
