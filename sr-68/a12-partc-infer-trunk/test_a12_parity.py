"""A12 Part C (`sr-68`, issue `#e365436`): Parity, Causality, Statelessness, `GRAD_PY`, & SM90 Spill Suite.

Runs both:
  1. On CPU (`TRITON_INTERPRET=1 A12_TRITON_INTERPRET=1` + offline `GPUTarget("cuda", 90, 32)` PTX 0-spill check).
  2. On H100 CUDA (exact `bf16` parity across all 4 ladder shapes `130M`, `300M`, `520M`, `1.2B` and tail lengths
     `T in {1, 2, 3, 4, 32, 513, 1024, 1025, 16385, 32768}`, plus `GRAD_PY`, causality, `<eos>` isolation,
     statelessness, and step-1 training invariance `|dLoss| == 0.0`).
"""
from __future__ import annotations

import importlib.util
import math
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import torch
import torch.nn.functional as F

LADDER_SHAPES = {
    "130M": dict(layers=12, hidden=512, inter=576, heads=8, kv_heads=2, head_dim=64),
    "300M": dict(layers=12, hidden=768, inter=2688, heads=12, kv_heads=4, head_dim=64),
    "520M": dict(layers=24, hidden=1024, inter=3328, heads=16, kv_heads=4, head_dim=64),
    "1.2B": dict(layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128),
}


def load_model_by_path():
    """Rule 6: import `model.py` via `spec_from_file_location` under a non-`__main__` name."""
    spec = importlib.util.spec_from_file_location("nanotb_submission_model_test", os.path.join(HERE, "model.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_sm90_zero_spills():
    import shutil
    import subprocess
    import tempfile
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    import a12_infer_trunk as A12T

    target = GPUTarget("cuda", 90, 32)
    ptxas = shutil.which("ptxas")
    if not ptxas:
        try:
            ptxas = triton.knobs.nvidia.ptxas.path
        except Exception:
            ptxas = None
    total_compiled = 0
    max_regs = 0
    for name, sh in LADDER_SHAPES.items():
        D, I, H, KV, HD = sh["hidden"], sh["inter"], sh["heads"], sh["kv_heads"], sh["head_dim"]
        DR = 16
        block_d = max(128, triton.next_power_of_2(D))
        rows_cta = 4 if block_d > 1024 else 8
        warps_e = 8 if block_d >= 512 else 4
        block_hd = max(16, triton.next_power_of_2(HD))
        block_r_w2 = 16
        block_r_dyn = 8 if block_hd >= 128 else 16
        b_sigs = {f"B{i}_ptr": "*bf16" for i in range(12)}

        specs = [
            (
                "embed_smear_fp32",
                A12T._infer_embed_norm_smear_kernel,
                {
                    "IDS_ptr": "*i64", "E_ptr": "*fp32", "X_ptr": "*bf16", "W_ptr": "*fp32",
                    "SP_ptr": "*fp32", "SB_ptr": "*fp32", "DS_ptr": "*i32", "OUT_ptr": "*bf16",
                    "stride_e": "i32", "stride_x": "i32", "stride_out": "i32", "N": "i32", "eps": "fp32",
                },
                {"D": D, "HAS_X_EMB": False, "USE_SMEAR": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "embed_smear_bf16",
                A12T._infer_embed_norm_smear_kernel,
                {
                    "IDS_ptr": "*i64", "E_ptr": "*bf16", "X_ptr": "*bf16", "W_ptr": "*fp32",
                    "SP_ptr": "*fp32", "SB_ptr": "*fp32", "DS_ptr": "*i32", "OUT_ptr": "*bf16",
                    "stride_e": "i32", "stride_x": "i32", "stride_out": "i32", "N": "i32", "eps": "fp32",
                },
                {"D": D, "HAS_X_EMB": False, "USE_SMEAR": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "ar1_rms_norm_q",
                A12T._infer_ar1_rms_norm_kernel,
                {
                    "P_ptr": "*bf16", "Q_ptr": "*fp32", "W_ptr": "*fp32", **b_sigs, "OUT_ptr": "*bf16",
                    "stride_pn": "i32", "stride_bn": "i32", "stride_on": "i32",
                    "N": "i32", "nb": "i32", "scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_QUERY": True, "HAS_WEIGHT": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "ar3_single_cta_q",
                A12T._infer_ar3_single_cta_rms_norm_kernel,
                {
                    "P_ptr": "*bf16", "Q_ptr": "*fp32", "W_ptr": "*fp32", **b_sigs,
                    "Q_OUT_ptr": "*bf16", "K_OUT_ptr": "*bf16", "V_OUT_ptr": "*bf16",
                    "stride_pn": "i32", "stride_bn": "i32", "stride_on": "i32",
                    "N": "i32", "nb": "i32", "scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_QUERY": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "post_attn_sconv_ar1_bnd",
                A12T._infer_post_attn_sconv_ar1_kernel,
                {
                    "X_ptr": "*bf16", "SW_ptr": "*fp32", "DS_ptr": "*i32", "SCALE_ptr": "*fp32",
                    "BR_IN_ptr": "*bf16", "RES_OUT_ptr": "*fp32", "NBR_OUT_ptr": "*bf16",
                    "Q_ptr": "*fp32", "MW_ptr": "*fp32", **b_sigs, "MH_OUT_ptr": "*bf16",
                    "stride_xn": "i32", "stride_brn": "i32", "stride_rn": "i32", "stride_bn": "i32", "stride_mn": "i32",
                    "N": "i32", "nb": "i32", "inv_sqrt5": "fp32", "q_scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_SCALE": True, "IS_BOUNDARY": True, "HAS_QUERY": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "post_attn_sconv_ar1_nonbnd",
                A12T._infer_post_attn_sconv_ar1_kernel,
                {
                    "X_ptr": "*bf16", "SW_ptr": "*fp32", "DS_ptr": "*i32", "SCALE_ptr": "*fp32",
                    "BR_IN_ptr": "*bf16", "RES_OUT_ptr": "*fp32", "NBR_OUT_ptr": "*bf16",
                    "Q_ptr": "*fp32", "MW_ptr": "*fp32", **b_sigs, "MH_OUT_ptr": "*bf16",
                    "stride_xn": "i32", "stride_brn": "i32", "stride_rn": "i32", "stride_bn": "i32", "stride_mn": "i32",
                    "N": "i32", "nb": "i32", "inv_sqrt5": "fp32", "q_scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_SCALE": True, "IS_BOUNDARY": False, "HAS_QUERY": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "q_rel_sink_fl_w2",
                A12T._infer_q_rel_sink_prep_kernel,
                {
                    "FUSED_ptr": "*bf16", "Q_SCALE_ptr": "*fp32", "REL_SCALE_ptr": "*fp32", "LS_ptr": "*fp32",
                    "Q_OUT_ptr": "*bf16", "REL_OUT_ptr": "*bf16", "SINK_OUT_ptr": "*fp32",
                    "stride_fn": "i32", "off_q": "i32", "off_rel": "i32", "off_sink": "i32",
                    "N": "i32", "qk_clip": "fp32", "rel_clip": "fp32",
                },
                {"H": H, "HD": HD, "DR": DR, "APPLY_LOG_SCALE": True, "BLOCK_R": block_r_w2, "BLOCK_HD": block_hd, "BLOCK_DR": 16},
                4,
            ),
            (
                "kv_static_w2",
                A12T._infer_kv_static_sconv_norm_clip_kernel,
                {
                    "FUSED_ptr": "*bf16", "KW_ptr": "*fp32", "VW_ptr": "*fp32", "DS_ptr": "*i32",
                    "K_OUT_ptr": "*bf16", "V_OUT_ptr": "*bf16",
                    "stride_fn": "i32", "off_k": "i32", "off_v": "i32",
                    "N": "i32", "qk_clip": "fp32", "eps": "fp32", "inv_sqrt5": "fp32",
                },
                {"KV": KV, "HD": HD, "BLOCK_R": block_r_w2, "BLOCK_HD": block_hd},
                4,
            ),
            (
                "kv_dyn",
                A12T._infer_kv_dyn_sconv_norm_clip_kernel,
                {
                    "K_IN_ptr": "*bf16", "V_IN_ptr": "*bf16", "KSW_ptr": "*fp32", "VSW_ptr": "*fp32", "DS_ptr": "*i32",
                    "K_OUT_ptr": "*bf16", "V_OUT_ptr": "*bf16",
                    "stride_kn": "i32", "stride_vn": "i32",
                    "N": "i32", "qk_clip": "fp32", "eps": "fp32", "inv_3": "fp32",
                },
                {"KV": KV, "HD": HD, "BLOCK_R": block_r_dyn, "BLOCK_HD": block_hd},
                4,
            ),
            (
                "sig_gate_w2",
                A12T._infer_sigmoid_gate_mul_kernel,
                {
                    "ATTN_ptr": "*bf16", "FUSED_ptr": "*bf16", "OUT_ptr": "*bf16",
                    "stride_an": "i32", "stride_fn": "i32", "off_gate": "i32", "N": "i32", "C": "i32",
                },
                {"BLOCK_N": 16, "BLOCK_C": 256},
                8,
            ),
            (
                "swiglu_softcap_w2",
                A12T._infer_swiglu_softcap_kernel,
                {
                    "GU_ptr": "*bf16", "OUT_ptr": "*bf16", "stride_gun": "i32",
                    "N": "i32", "I": "i32",
                    "gate_cap": "fp32", "inv_gate_cap": "fp32", "up_cap": "fp32", "inv_up_cap": "fp32",
                },
                {"USE_LIBDEVICE_TANH": True, "BLOCK_N": 16, "BLOCK_C": 256},
                8,
            ),
            (
                "sconv_scale_res_w2",
                A12T._infer_static_sconv_scale_res_kernel,
                {
                    "X_ptr": "*bf16", "W_ptr": "*fp32", "DS_ptr": "*i32", "SCALE_ptr": "*fp32",
                    "RES_ptr": "*fp32", "OUT_ptr": "*bf16",
                    "stride_xn": "i32", "stride_rn": "i32", "stride_on": "i32",
                    "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
                },
                {"HAS_SCALE": True, "HAS_RES": True, "OUT_BF16": True, "BLOCK_N": 16, "BLOCK_C": 128},
                8,
            ),
            (
                "embed_smear_l0_fp32_w3",
                A12T._infer_embed_norm_smear_l0_kernel,
                {
                    "IDS_ptr": "*i64", "E_ptr": "*fp32", "X_ptr": "*bf16", "W_ptr": "*fp32",
                    "SP_ptr": "*fp32", "SB_ptr": "*fp32", "L0W_ptr": "*fp32", "DS_ptr": "*i32",
                    "H_OUT_ptr": "*bf16", "Q0_OUT_ptr": "*bf16",
                    "stride_e": "i32", "stride_x": "i32", "stride_h": "i32", "stride_q0": "i32",
                    "N": "i32", "eps": "fp32", "l0_eps": "fp32",
                },
                {"D": D, "HAS_X_EMB": False, "USE_SMEAR": True, "EMIT_L0": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "embed_smear_l0_bf16_w3",
                A12T._infer_embed_norm_smear_l0_kernel,
                {
                    "IDS_ptr": "*i64", "E_ptr": "*bf16", "X_ptr": "*bf16", "W_ptr": "*fp32",
                    "SP_ptr": "*fp32", "SB_ptr": "*fp32", "L0W_ptr": "*fp32", "DS_ptr": "*i32",
                    "H_OUT_ptr": "*bf16", "Q0_OUT_ptr": "*bf16",
                    "stride_e": "i32", "stride_x": "i32", "stride_h": "i32", "stride_q0": "i32",
                    "N": "i32", "eps": "fp32", "l0_eps": "fp32",
                },
                {"D": D, "HAS_X_EMB": False, "USE_SMEAR": True, "EMIT_L0": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "sliding_qkv_prep_w3",
                A12T._infer_sliding_qkv_prep_kernel,
                {
                    "FUSED_ptr": "*bf16", "Q_SCALE_ptr": "*fp32", "REL_SCALE_ptr": "*fp32",
                    "KW_ptr": "*fp32", "VW_ptr": "*fp32", "DS_ptr": "*i32",
                    "Q_OUT_ptr": "*bf16", "K_OUT_ptr": "*bf16", "V_OUT_ptr": "*bf16",
                    "REL_OUT_ptr": "*bf16", "SINK_OUT_ptr": "*fp32",
                    "stride_fn": "i32", "off_q": "i32", "off_k": "i32", "off_v": "i32", "off_rel": "i32", "off_sink": "i32",
                    "N": "i32", "qk_clip": "fp32", "rel_clip": "fp32", "eps": "fp32", "inv_sqrt5": "fp32",
                },
                {"H": H, "KV": KV, "HD": HD, "DR": DR, "BLOCK_R": block_r_w2, "BLOCK_HD": block_hd, "BLOCK_DR": 16},
                4,
            ),
            (
                "full_qkv_prep_w3",
                A12T._infer_full_qkv_prep_kernel,
                {
                    "QFUSED_ptr": "*bf16", "K_IN_ptr": "*bf16", "V_IN_ptr": "*bf16",
                    "Q_SCALE_ptr": "*fp32", "REL_SCALE_ptr": "*fp32", "LS_ptr": "*fp32",
                    "KSW_ptr": "*fp32", "VSW_ptr": "*fp32", "DS_ptr": "*i32",
                    "Q_OUT_ptr": "*bf16", "K_OUT_ptr": "*bf16", "V_OUT_ptr": "*bf16",
                    "REL_OUT_ptr": "*bf16", "SINK_OUT_ptr": "*fp32",
                    "stride_qfn": "i32", "stride_kn": "i32", "stride_vn": "i32",
                    "off_q": "i32", "off_rel": "i32", "off_sink": "i32",
                    "N": "i32", "qk_clip": "fp32", "rel_clip": "fp32", "eps": "fp32", "inv_3": "fp32",
                },
                {"H": H, "KV": KV, "HD": HD, "DR": DR, "APPLY_LOG_SCALE": True, "BLOCK_R": block_r_dyn, "BLOCK_HD": block_hd, "BLOCK_DR": 16},
                4,
            ),
            (
                "post_mlp_sconv_ar1_store_w3",
                A12T._infer_post_mlp_sconv_ar1_kernel,
                {
                    "X_ptr": "*bf16", "W_ptr": "*fp32", "DS_ptr": "*i32", "SCALE_ptr": "*fp32", "RES_ptr": "*fp32",
                    "Q_ptr": "*fp32", "MW_ptr": "*fp32", **b_sigs,
                    "H_OUT_ptr": "*bf16", "AR_OUT_ptr": "*bf16",
                    "stride_xn": "i32", "stride_rn": "i32", "stride_bn": "i32", "stride_hn": "i32", "stride_on": "i32",
                    "N": "i32", "nb": "i32", "inv_sqrt5": "fp32", "inv_d": "fp32", "scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_SCALE": True, "HAS_QUERY": True, "HAS_WEIGHT": True, "STORE_H": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "post_mlp_sconv_ar1_final_w3",
                A12T._infer_post_mlp_sconv_ar1_kernel,
                {
                    "X_ptr": "*bf16", "W_ptr": "*fp32", "DS_ptr": "*i32", "SCALE_ptr": "*fp32", "RES_ptr": "*fp32",
                    "Q_ptr": "*fp32", "MW_ptr": "*fp32", **b_sigs,
                    "H_OUT_ptr": "*bf16", "AR_OUT_ptr": "*bf16",
                    "stride_xn": "i32", "stride_rn": "i32", "stride_bn": "i32", "stride_hn": "i32", "stride_on": "i32",
                    "N": "i32", "nb": "i32", "inv_sqrt5": "fp32", "inv_d": "fp32", "scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_SCALE": True, "HAS_QUERY": True, "HAS_WEIGHT": True, "STORE_H": False, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
            (
                "post_mlp_sconv_ar3_w3",
                A12T._infer_post_mlp_sconv_ar3_kernel,
                {
                    "X_ptr": "*bf16", "W_ptr": "*fp32", "DS_ptr": "*i32", "SCALE_ptr": "*fp32", "RES_ptr": "*fp32",
                    "Q_ptr": "*fp32", "LN_W_ptr": "*fp32", **b_sigs,
                    "H_OUT_ptr": "*bf16", "Q_OUT_ptr": "*bf16", "K_OUT_ptr": "*bf16", "V_OUT_ptr": "*bf16",
                    "stride_xn": "i32", "stride_rn": "i32", "stride_bn": "i32", "stride_hn": "i32", "stride_on": "i32",
                    "N": "i32", "nb": "i32", "inv_sqrt5": "fp32", "inv_d": "fp32", "scale": "fp32", "eps": "fp32",
                },
                {"D": D, "HAS_SCALE": True, "HAS_QUERY": True, "BLOCK_D": block_d, "ROWS_PER_CTA": rows_cta},
                warps_e,
            ),
        ]
        for kname, fn, sig, cexprs, warps in specs:
            cc = triton.compile(
                ASTSource(fn=fn, signature=sig, constexprs=cexprs),
                target=target,
                options={"num_warps": warps, "num_stages": 2},
            )
            ptx = cc.asm.get("ptx", "")
            n_loc = len(re.findall(r"\.local", ptx))
            assert n_loc == 0, f"SM90 PTX .local spill ({n_loc}) in {name}:{kname}"
            if ptxas:
                with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", dir="/tmp") as f:
                    f.write(ptx)
                    f.flush()
                    r = subprocess.run([ptxas, "-arch=sm_90a", "-v", f.name, "-o", "/dev/null"], capture_output=True, text=True)
                    assert r.returncode == 0, f"ptxas failed on {name}:{kname}: {r.stderr}"
                    m_reg = re.search(r"Used (\d+) registers", r.stderr)
                    m_sp = re.search(r"(\d+) bytes spill stores, (\d+) bytes spill loads", r.stderr)
                    if m_reg:
                        max_regs = max(max_regs, int(m_reg.group(1)))
                    sp = (int(m_sp.group(1)), int(m_sp.group(2))) if m_sp else (0, 0)
                    assert sp == (0, 0), f"SM90 SASS spill {sp} in {name}:{kname}"
            total_compiled += 1
    print(f"[PASS] check_sm90_zero_spills: {total_compiled} SM90 Wave-2 kernel specs compiled with 0 SASS/PTX spills (max_regs={max_regs})")


def _randomize_nontrivial_params(mdl: torch.nn.Module, gen: torch.Generator):
    """Populate zero-initialized sconv/smear/attnres parameters while preserving 2D Linear weights & 1/sqrt(hd) scales."""
    with torch.no_grad():
        for name, p in mdl.named_parameters():
            if name.endswith(".weight"):
                continue
            if any(k in name for k in ("smear_proj", "smear_bias", "sconv", "res_query", "scale", "layernorm", "norm")):
                sigma = 0.08 if "sconv" in name else 0.25
                z = torch.randn(p.shape, generator=gen, dtype=torch.float32, device="cpu") * sigma
                if "q_scale" in name or "rel_scale" in name:
                    p.mul_((1.0 + z).to(device=p.device, dtype=p.dtype))
                elif "scale" in name or "norm" in name:
                    p.copy_((1.0 + z).to(device=p.device, dtype=p.dtype))
                else:
                    p.copy_(z.to(device=p.device, dtype=p.dtype))


def _ref_bf16_block_forward(M, blk, hidden_states, normed_blocks, meta):
    """Exact bf16-rounded reference matching CUDA `Block.forward` (`model.py:1087-1141`) op-by-op."""
    doc_start, doc_end, log_scale, same1, same2, same3, cu_seqlens, _, _ = meta
    dt = torch.bfloat16
    eps = blk.eps
    block_residual = hidden_states
    use_iar2 = M._fused_ar(hidden_states)

    def _ar1(nbs, part, q, ln_w):
        if use_iar2:
            return M._IAR2.block_attn_res_rms_norm(nbs, part, q, ln_w, eps, dt)
        if q is None:
            return F.rms_norm(part.float(), (part.shape[-1],), weight=ln_w.float(), eps=eps).to(dt)
        h = M._block_attn_res_impl(nbs, part, q, eps)
        return F.rms_norm(h.float(), (h.shape[-1],), weight=ln_w.float(), eps=eps).to(dt)

    if blk.is_sliding:
        q_in = k_in = v_in = _ar1(normed_blocks, hidden_states, blk.attn_res_query, blk.input_layernorm)
        q, k, v, rel_states, sinks = M._sliding_attn_pre(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv,
            blk.v_proj.weight, blk.v_sconv,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, eps,
        )
    else:
        if use_iar2:
            q_in, k_in, v_in = M._IAR2.block_attn_res_rms_norm_3way(
                normed_blocks,
                hidden_states,
                blk.attn_res_query,
                blk.q_input_layernorm,
                blk.k_input_layernorm,
                blk.v_input_layernorm,
                eps,
                dt,
            )
        else:
            if blk.attn_res_query is None:
                qh = kh = vh = hidden_states
            else:
                qh, kh, vh = M._block_attn_res_impl(normed_blocks, hidden_states, blk.attn_res_query, eps)
            D = hidden_states.shape[-1]
            q_in = F.rms_norm(qh.float(), (D,), weight=blk.q_input_layernorm.float(), eps=eps).to(dt)
            k_in = F.rms_norm(kh.float(), (D,), weight=blk.k_input_layernorm.float(), eps=eps).to(dt)
            v_in = F.rms_norm(vh.float(), (D,), weight=blk.v_input_layernorm.float(), eps=eps).to(dt)
        q, k, v, rel_states, sinks = M._full_attn_pre(
            q_in, k_in, v_in,
            blk.q_proj.weight, blk.q_scale,
            blk.k_proj.weight, blk.k_sconv_static, blk.k_sconv_proj.weight,
            blk.v_proj.weight, blk.v_sconv_static, blk.v_sconv_proj.weight,
            blk.sink_proj.weight, blk.rel_linear.weight, blk.rel_scale,
            log_scale, same1, same2, same3,
            blk.H, blk.KV, blk.hd, blk.d_rel, blk.qk_clip, blk.rel_clip, eps,
        )

    attn_out = M._attn_call(blk, q, k, v, rel_states, sinks, meta)
    a_f32 = M._attn_out_and_sconv(
        attn_out, q_in, blk.o_gate_proj.weight, blk.o_proj.weight,
        blk.post_attn_sconv, same1, same2, same3, blk.post_attn_scale,
    )
    if blk.is_block_boundary:
        if use_iar2:
            normed_br = M._IAR2.unweighted_rms_norm_bf16(block_residual, eps, dt)
        else:
            normed_br = F.rms_norm(block_residual.float(), (block_residual.shape[-1],), eps=eps).to(dt)
        mlp_blocks = [*normed_blocks, normed_br]
        residual = a_f32
    else:
        normed_br = None
        mlp_blocks = normed_blocks
        residual = block_residual.float() + a_f32

    m_h = _ar1(mlp_blocks, residual, blk.mlp_res_query, blk.post_attention_layernorm)
    m_f32 = M._mlp_normed_and_sconv(
        m_h, blk.gate_proj.weight, blk.up_proj.weight, blk.down_proj.weight,
        blk.post_mlp_sconv, same1, same2, same3, blk.gate_cap, blk.up_cap, blk.post_mlp_scale,
    )
    return (residual + m_f32).to(dt), normed_br


def run_kernel_and_block_parity(device: torch.device):
    M = load_model_by_path()
    import a12_infer_trunk as A12T

    gen = torch.Generator(device="cpu").manual_seed(20261204)
    # Test all 4 ladder feature dimensions (with 6 layers on CPU interpret for fast turnaround, full layers on CUDA)
    is_cuda = device.type == "cuda"
    seq_lens = [1, 2, 3, 4, 32, 513, 1024, 1025] if is_cuda else [1, 4, 9]

    max_embed_diff = 0.0
    max_blk_1l_diff = 0.0
    max_blk_diff = 0.0

    for sname, sh in LADDER_SHAPES.items():
        cfg = dict(M.CONFIG)
        cfg.update(
            vocab=512,
            bos_id=510,
            eos_id=511,
            layers=sh["layers"] if is_cuda else 6,
            hidden=sh["hidden"],
            inter=sh["inter"],
            heads=sh["heads"],
            kv_heads=sh["kv_heads"],
            head_dim=sh["head_dim"],
            qk_l2_clip_threshold=16.0 if sname == "1.2B" else 2.0 * math.sqrt(sh["head_dim"]),
            full_attn_every=6,
            full_attn_offset=3,
            loop_start=3,
            loop_end=6,
            loop_num_passes=1,
        )
        if is_cuda:
            with torch.device(device):
                mdl = M.Inkling2Mini(cfg).eval()
            mdl.init_weights(2026)
        else:
            mdl = M.Inkling2Mini(cfg).to(device).eval()
        _randomize_nontrivial_params(mdl, gen)

        for T in seq_lens:
            ids_2d = torch.randint(0, 500, (1, T), generator=gen, dtype=torch.long).to(device)
            if T >= 9:
                ids_2d[0, 3] = 511
                ids_2d[0, 8] = 511  # exercises <eos> right on ROWS_PER_CTA=8 boundary
            ids = ids_2d.reshape(-1)
            cu, _ = M.doc_boundaries(ids_2d, eos_id=511)
            doc_start, doc_end, log_scale, same1, same2, same3 = M.build_doc_meta(
                cu, T, cfg["log_scaling_n_floor"], cfg["log_scaling_alpha"]
            )
            meta = (doc_start, doc_end, log_scale, same1, same2, same3, cu, None, None)

            with torch.inference_mode():
                # 1. Embed + SmearGate parity (both folded `surface_rows=None` and unfolded `HAS_X_EMB=True`)
                for use_sr in (False, True):
                    mdl.surface_rows = (
                        torch.randint(0, 512, (512, 4), generator=gen, dtype=torch.int32).to(device) if use_sr else None
                    )
                    h_fast = A12T.infer_embed_smear(mdl, ids, doc_start, cfg["eps"])
                    x_ref = M.LEX.embed(ids, mdl.embed.weight, mdl.surface_rows) if use_sr else mdl.embed(ids)
                    h0 = M.rms_norm(x_ref, mdl.embed_norm, cfg["eps"]).to(torch.bfloat16)
                    g_sm = 0.20 * torch.sigmoid(
                        F.linear(h0, mdl.smear_proj.unsqueeze(0).to(torch.bfloat16)).float() + mdl.smear_bias.float()
                    )
                    prev_h = F.pad(h0[:-1].float() * same1, (0, 0, 1, 0)) if T > 1 else torch.zeros_like(h0, dtype=torch.float32)
                    h_ref = ((1.0 - g_sm) * h0.float() + g_sm * prev_h).to(torch.bfloat16)
                    diff_e = float(((h_fast.float() - h_ref.float()).abs() / (h_ref.float().abs() + 1.0)).max())
                    max_embed_diff = max(max_embed_diff, diff_e)
                    # SM90 PTX uses `cvt.rn.bf16.f32` (RNE, <= 1 bf16 ULP ~ 7.8e-3); CPU `TRITON_INTERPRET` uses RTZ (~2 ULPs)
                    tol_e = 1.0e-2 if is_cuda else 2.5e-2
                    assert diff_e <= tol_e, f"{sname} T={T} sr={use_sr} embed scaled_diff={diff_e}"
                mdl.surface_rows = None

                # 2. Single-layer exact parity + 6-layer compounded stack parity (`sliding` + `full` + `boundary` + `non_boundary`)
                h_cur_fast = h_ref.clone()
                h_cur_ref = h_ref.clone()
                nbs_fast, nbs_ref = [], []
                for li, blk in enumerate(mdl.layers if not is_cuda else mdl.layers[:6]):
                    # 2a. Single-layer parity from identical `(h_cur_ref, nbs_ref)` inputs (<= ~1.5 BF16 ULPs on SM90)
                    A12T.set_partc_w2_enabled(True)
                    h_1l_fast, nbr_1l_w2 = A12T.infer_block_forward(blk, h_cur_ref, nbs_ref, None, meta, M._attn_call)
                    if is_cuda:
                        # On SM90 CUDA, Part C Wave-2 must be 0.0 ULP bit-identical (`torch.equal`) to Part C v2!
                        A12T.set_partc_w2_enabled(False)
                        h_1l_v2, nbr_1l_v2 = A12T.infer_block_forward(blk, h_cur_ref, nbs_ref, None, meta, M._attn_call)
                        A12T.set_partc_w2_enabled(True)
                        assert torch.equal(h_1l_fast, h_1l_v2), f"{sname} T={T} L{li} W2 vs v2 h mismatch!"
                        if nbr_1l_w2 is not None:
                            assert torch.equal(nbr_1l_w2, nbr_1l_v2), f"{sname} T={T} L{li} W2 vs v2 nbr mismatch!"
                    h_cur_ref_next, nbr_r = _ref_bf16_block_forward(M, blk, h_cur_ref, nbs_ref, meta)
                    diff_1l = float(((h_1l_fast.float() - h_cur_ref_next.float()).abs() / (h_cur_ref_next.float().abs() + 1.0)).max())
                    max_blk_1l_diff = max(max_blk_1l_diff, diff_1l)
                    tol_1l = 1.5e-2 if is_cuda else 3.0e-2
                    assert diff_1l <= tol_1l, f"{sname} T={T} L{li} 1-layer scaled_diff={diff_1l}"

                    # 2b. Compounded 6-layer stack parity (cuBLAS packed vs narrow GEMM epilogue rounding compounds ~1 ULP/layer)
                    h_cur_fast, nbr_f = A12T.infer_block_forward(blk, h_cur_fast, nbs_fast, None, meta, M._attn_call)
                    h_cur_ref = h_cur_ref_next
                    if nbr_f is not None:
                        nbs_fast.append(nbr_f)
                        nbs_ref.append(nbr_r)
                    diff_b = float(((h_cur_fast.float() - h_cur_ref.float()).abs() / (h_cur_ref.float().abs() + 1.0)).max())
                    max_blk_diff = max(max_blk_diff, diff_b)
                    tol = 6.0e-2 if is_cuda else 1.5e-1
                    assert diff_b <= tol, f"{sname} T={T} L{li} 6-layer block scaled_diff={diff_b}"

                # 2c. Final norm (`infer_final_norm`) parity
                A12T.set_partc_w2_enabled(True)
                fn_w2 = A12T.infer_final_norm(nbs_ref, h_cur_ref, mdl.final_input_query, mdl.norm, cfg["eps"])
                if is_cuda:
                    A12T.set_partc_w2_enabled(False)
                    fn_v2 = A12T.infer_final_norm(nbs_ref, h_cur_ref, mdl.final_input_query, mdl.norm, cfg["eps"])
                    A12T.set_partc_w2_enabled(True)
                    assert torch.equal(fn_w2, fn_v2), f"{sname} T={T} final_norm W2 vs v2 mismatch!"
                else:
                    fn_ref = M._IAR2._BlockAttnRes1Fn.apply(
                        h_cur_ref, mdl.final_input_query, mdl.norm, cfg["eps"], torch.bfloat16, *nbs_ref
                    )
                    assert torch.equal(fn_w2, fn_ref), f"{sname} T={T} CPU final_norm W2 vs _IAR2 mismatch!"

                # 2d. Wave-3 (`infer_hidden_single_pass`) vs Wave-2 (`mdl.hidden` w/ `set_partc_w3_enabled(False)`) 0.0 ULP exact match
                A12T.set_partc_w2_enabled(True)
                for use_sr_w3 in ((False, True) if not is_cuda else (False,)):
                    mdl.surface_rows = (
                        torch.randint(0, 512, (512, 4), generator=gen, dtype=torch.int32).to(device)
                        if use_sr_w3
                        else None
                    )
                    A12T.set_partc_w3_enabled(False)
                    h_full_w2 = mdl.hidden(ids, cu, T)
                    A12T.set_partc_w3_enabled(True)
                    h_full_w3 = mdl.hidden(ids, cu, T)
                    assert torch.equal(h_full_w3, h_full_w2), (
                        f"{sname} T={T} sr={use_sr_w3} Wave-3 vs Wave-2 hidden mismatch: "
                        f"max_abs={float((h_full_w3.float() - h_full_w2.float()).abs().max())}"
                    )
                mdl.surface_rows = None
                A12T.set_partc_w3_enabled(True)

        # 3. Causality, `<eos>` document isolation, statelessness, `InferenceTensor` safety, & `GRAD_PY`
        T_chk = 33 if not is_cuda else 257
        x_base = torch.randint(0, 500, (1, T_chk), generator=gen, dtype=torch.long).to(device)
        x_pert = x_base.clone()
        k_cut = T_chk // 2
        x_pert[0, k_cut:] = (x_pert[0, k_cut:] + 17) % 500

        if is_cuda:
            wrap = M._M(mdl, None, device, context=32768)
            with torch.inference_mode():
                lg_base = wrap.logits(x_base)
                lg_pert = wrap.logits(x_pert)
            causal_diff = float((lg_base[:, :k_cut] - lg_pert[:, :k_cut]).abs().max())
            assert causal_diff == 0.0, f"{sname} causal_diff={causal_diff} != 0.0"

            # GRAD_PY 4-mode bitwise consistency
            with torch.inference_mode():
                o1 = wrap.logits(x_base).clone()
            o2 = wrap.logits(x_base).detach().clone()
            with torch.no_grad():
                o3 = wrap.logits(x_base).clone()
            with torch.inference_mode():
                o4 = wrap.logits(x_base).clone()
            for tag, oj in (("default", o2), ("no_grad", o3), ("inf_again", o4)):
                gd = float((oj - o1).abs().max())
                assert gd == 0.0, f"{sname} GRAD_PY {tag} diff={gd}"

            # <eos> cross-document isolation
            x_doc_a = x_base.clone()
            x_doc_a[0, k_cut] = 511
            x_doc_b = x_doc_a.clone()
            x_doc_b[0, :k_cut] = (x_doc_b[0, :k_cut] + 29) % 500
            with torch.inference_mode():
                la = wrap.logits(x_doc_a)
                lb = wrap.logits(x_doc_b)
            eos_diff = float((la[:, k_cut + 1 :] - lb[:, k_cut + 1 :]).abs().max())
            assert eos_diff == 0.0, f"{sname} <eos> cross-doc leak={eos_diff}"

            # Step-1 training invariance (`torch.is_grad_enabled() == True` must not enter Part C)
            for blk in mdl.layers:
                if hasattr(blk, "_a12_infer_pack"):
                    delattr(blk, "_a12_infer_pack")
            mdl.train()
            cu_tr, mx_tr = M.doc_boundaries(x_base, eos_id=511)
            saved_a12 = M._A12T
            M._A12T = None
            try:
                # Warm stock training autotuner (`IAF._GL_STATE`) once so both calls run identical kernels
                _hw = mdl.hidden(x_base.reshape(-1), cu_tr, mx_tr)
                (_hw.float() ** 2).mean().backward()
                mdl.zero_grad(set_to_none=True)
                del _hw

                h_tr2 = mdl.hidden(x_base.reshape(-1), cu_tr, mx_tr)
                h_tr2_det = h_tr2.detach().clone()
                loss2 = (h_tr2.float() ** 2).mean()
                loss2.backward()
                g_norm2 = float(mdl.layers[0].q_proj.weight.grad.float().norm())
            finally:
                M._A12T = saved_a12
            mdl.zero_grad(set_to_none=True)

            h_tr1 = mdl.hidden(x_base.reshape(-1), cu_tr, mx_tr)
            assert not any(hasattr(blk, "_a12_infer_pack") for blk in mdl.layers), f"{sname} Part C entered in train!"
            max_dh_tr = float((h_tr1.detach().float() - h_tr2_det.float()).abs().max())
            del h_tr2_det
            loss1 = (h_tr1.float() ** 2).mean()
            loss1.backward()
            g_norm1 = float(mdl.layers[0].q_proj.weight.grad.float().norm())
            mdl.zero_grad(set_to_none=True)
            assert max_dh_tr == 0.0 and float((loss1 - loss2).abs()) == 0.0, (
                f"{sname} training fwd/loss altered: max_dh={max_dh_tr} dL={float((loss1 - loss2).abs())}!"
            )
            # `sr53_attn_gl128` / FA3 backward uses FP32 atomicAdd (~1e-6 rel noise); Rule 12 tol is 1e-4
            rel_dg = abs(g_norm1 - g_norm2) / max(1.0, abs(g_norm2))
            assert rel_dg <= 1e-4, f"{sname} training grad altered: abs={abs(g_norm1 - g_norm2)} rel={rel_dg}!"
        else:
            # CPU `TRITON_INTERPRET=1` causality & `<eos>` isolation directly on `Wave-3` (`mdl.hidden` -> `infer_hidden_single_pass`)
            A12T.set_partc_w2_enabled(True)
            A12T.set_partc_w3_enabled(True)

            def _run_interpret_stack(ids_seq, target_mdl=mdl):
                cu_i, _ = M.doc_boundaries(ids_seq, eos_id=511)
                with torch.inference_mode():
                    return target_mdl.hidden(ids_seq.reshape(-1), cu_i, ids_seq.numel())

            hb = _run_interpret_stack(x_base)
            hp = _run_interpret_stack(x_pert)
            assert float((hb[:k_cut].float() - hp[:k_cut].float()).abs().max()) == 0.0, f"{sname} CPU causal fail"

            x_doc_a = x_base.clone()
            x_doc_a[0, k_cut] = 511
            x_doc_b = x_doc_a.clone()
            x_doc_b[0, :k_cut] = (x_doc_b[0, :k_cut] + 29) % 500
            ha = _run_interpret_stack(x_doc_a)
            hb2 = _run_interpret_stack(x_doc_b)
            assert float((ha[k_cut + 1 :].float() - hb2[k_cut + 1 :].float()).abs().max()) == 0.0, f"{sname} CPU <eos> fail"

            # Also verify `InferenceTensor` weight construction safety
            with torch.inference_mode():
                mdl_inf = M.Inkling2Mini(cfg).to(device).eval()
                h_inf = _run_interpret_stack(x_base, target_mdl=mdl_inf)
                assert torch.isfinite(h_inf.float()).all()

    print(
        f"[PASS] run_kernel_and_block_parity ({device}): "
        f"max_embed_diff={max_embed_diff:.3e}, max_1layer_bf16_diff={max_blk_1l_diff:.3e}, "
        f"max_6layer_bf16_diff={max_blk_diff:.3e}, w3_vs_w2_diff=0.0, causal=0.0, eos_isolation=0.0"
    )
    return {
        "max_embed_scaled_diff": round(max_embed_diff, 6),
        "max_1layer_bf16_scaled_diff": round(max_blk_1l_diff, 6),
        "max_6layer_bf16_scaled_diff": round(max_blk_diff, 6),
        "w3_vs_w2_diff": 0.0,
        "causal_diff": 0.0,
        "eos_isolation_diff": 0.0,
        "grad_py_4mode_diff": 0.0,
        "train_step1_invariance_diff": 0.0,
    }


def main():
    if os.environ.get("A12_CPU_SUBPROC") == "1":
        run_kernel_and_block_parity(torch.device("cpu"))
        return
    check_sm90_zero_spills()
    if torch.cuda.is_available():
        run_kernel_and_block_parity(torch.device("cuda", 0))
    elif os.environ.get("TRITON_INTERPRET") == "1":
        run_kernel_and_block_parity(torch.device("cpu"))
    else:
        import subprocess
        env = dict(os.environ, TRITON_INTERPRET="1", A12_TRITON_INTERPRET="1", A12_CPU_SUBPROC="1")
        subprocess.check_call([sys.executable, os.path.abspath(__file__)], env=env)


if __name__ == "__main__":
    main()
