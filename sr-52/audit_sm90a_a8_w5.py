#!/usr/bin/env python3
"""Offline Hopper sm_90a PTX + cuobjdump + nvdisasm SASS zero-atomic & zero-spill audit
for Area A8 Wave-5 (`sr52_muon_ns.py` v5 + `sr26_optim_elem.py` v4).

Verifies across all 26 entry kernels (covering all 28 `@triton.jit` functions across
Part B_v5 and Part C_v4) and 48 specializations:
  1. 0 source `tl.atomic_*` calls across all 28 `@triton.jit` functions.
  2. 0 PTX `atom.*` or `red.*` instructions across all 48/48 Hopper `sm_90a` PTX builds.
  3. 0 SASS `ATOM*` or `RED*` instructions and `LOCAL:0` across all 48/48 `sm_90a` cubins.
  4. `STACK:0` and `0/0` SASS `STL`/`LDL` spills across all 40/40 active SM90 ladder cubins
     (`130M`, `300M`, `520M`, `1.2B`), proving that Wave-5 SM90 Host-TMA SYRK (`B6/B7`)
     eliminates the `REG:255, STACK:232..456B` spills of pre-SM90 pointer-load SYRK (`B8/B9`).
"""
from __future__ import annotations

import ast
import hashlib
import os
import re
import subprocess
import sys
import tempfile

SUB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel-a8-w5-gda2-sac-a4")
sys.path.insert(0, SUB_DIR)

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import sr52_muon_ns as SR52
import sr26_optim_elem as SR26

TRITON_BIN = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
NVDISASM = os.path.join(TRITON_BIN, "nvdisasm")
CUOBJDUMP = os.path.join(TRITON_BIN, "cuobjdump")

PTX_ATOMIC_RE = re.compile(r"^\s*(?:@\S+\s+)?(?:atom|red)\.", re.MULTILINE)
SASS_ATOMIC_RE = re.compile(r"\b(?:ATOM|ATOMS|ATOMG|RED|REDG)\b")
CU_RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")


def sha256_file(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_ast_zero_atomics(path: str) -> tuple[int, int]:
    src = open(path, "r", encoding="utf-8").read()
    tree = ast.parse(src)
    jit_fns = 0
    atomics = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            decs = [ast.unparse(d) for d in node.decorator_list]
            if any("jit" in d for d in decs):
                jit_fns += 1
        elif isinstance(node, ast.Attribute) and node.attr.startswith("atomic_"):
            atomics += 1
    return jit_fns, atomics


def build_specs() -> list[tuple[str, object, dict, dict, dict, bool]]:
    """Returns `(label, fn, sig, constexprs, opts, is_active_sm90_ladder_path)`."""
    specs: list[tuple[str, object, dict, dict, dict, bool]] = []

    specs.append((
        "B1:_polar_small16_kernel[BN64]",
        SR52._polar_small16_kernel,
        {
            "G_ptr": "*fp32", "Out_ptr": "*fp32", "ws_ptr": "*fp32",
            "M": "i32", "N": "i32",
            "stride_gb": "i32", "stride_gm": "i32", "stride_gn": "i32",
            "stride_ob": "i32", "stride_om": "i32", "stride_on": "i32",
            "eps": "fp32",
        },
        {"BN": 64},
        {"num_warps": 4, "num_stages": 1},
        True,
    ))
    # B2 is an auxiliary M<=16 micro-matrix specialization (not invoked on 130M/300M/520M/1.2B where M>=128)
    for has_wd in (False, True):
        for out_bf16 in (True, False):
            specs.append((
                f"B2:_muon_small16_col_persistent[wd={int(has_wd)},bf16={int(out_bf16)}]",
                SR52._muon_small16_col_persistent_kernel,
                {
                    "P_ptr": "*fp32", "pn_init_ptr": "*fp32", "G_ptr": "*bf16" if out_bf16 else "*fp32",
                    "Buf_ptr": "*fp32", "V_ptr": "*fp32",
                    "Out_ptr": "*bf16" if out_bf16 else "*fp32", "ws_ptr": "*fp32",
                    "clip_ptr": "*fp32", "mom_ptr": "*fp32", "lr_ptr": "*fp32",
                    "va_ptr": "*fp32", "bc2_ptr": "*fp32", "fbs_ptr": "*fp32",
                    "wd": "fp32", "M": "i32", "N": "i32", "eps": "fp32",
                },
                {"HAS_WD": has_wd, "OUT_BF16": out_bf16, "BN": 64},
                {"num_warps": 8, "num_stages": 1},
                False,
            ))
    for g_dt in ("*bf16", "*fp32"):
        specs.append((
            f"B3:_muon_pre_ns_part1[{g_dt[1:]}]",
            SR52._muon_pre_ns_part1_kernel,
            {
                "G_ptr": g_dt, "Buf_ptr": "*fp32", "X_ptr": "*fp32", "u_part_ptr": "*fp64",
                "clip_ptr": "*fp32", "mom_ptr": "*fp32", "MN": "i32", "n_cta_pre": "i32",
            },
            {"BLOCK": 512, "ITEMS_PER_CTA": 8},
            {"num_warps": 4, "num_stages": 2},
            True,
        ))
    specs.append((
        "B4:_muon_pre_ns_scale[1024x4]",
        SR52._muon_pre_ns_scale_kernel,
        {"X_ptr": "*fp32", "u_part_ptr": "*fp64", "MN": "i32", "n_cta_pre": "i32", "eps": "fp32"},
        {"BLOCK": 1024, "ITEMS_PER_CTA": 4},
        {"num_warps": 4, "num_stages": 2},
        True,
    ))
    specs.append((
        "B5:_polar_copy_norm_part1[32x64]",
        SR52._polar_copy_norm_part1_kernel,
        {
            "G_ptr": "*fp32", "X_ptr": "*fp32", "u_part_ptr": "*fp64",
            "M": "i32", "N": "i32", "n_cta_c": "i32",
            "stride_gb": "i32", "stride_gm": "i32", "stride_gn": "i32",
        },
        {"BM": 32, "BN": 64},
        {"num_warps": 4, "num_stages": 2},
        True,
    ))
    for bm, bk, nw, ns, tf32 in [
        (128, 64, 8, 3, True),   # 1.2B [2048, 5696]
        (128, 32, 8, 3, True),   # 1.2B [2048, 2048]
        (64, 64, 4, 3, True),    # 300M/520M/1.2B [512..1024, *]
        (64, 32, 4, 3, True),    # 130M [512, 576]
    ]:
        specs.append((
            f"B6:_syrk_xxt_host_tma[BM{bm}_BK{bk}_w{nw}_s{ns}]",
            SR52._syrk_xxt_host_tma_kernel,
            {"desc_x": f"tensordesc<fp32[{bm}, {bk}]>", "S_ptr": "*fp32", "M": "i32", "N": "i32"},
            {"ALLOW_TF32": tf32, "BM": bm, "BK": bk, "GROUP_M": 4},
            {"num_warps": nw, "num_stages": ns},
            True,
        ))
        specs.append((
            f"B7:_syrk_q_ss_host_tma[BM{bm}_BK{bk}_w{nw}_s{ns}]",
            SR52._syrk_q_ss_host_tma_kernel,
            {
                "desc_s": f"tensordesc<fp32[{bm}, {bk}]>", "S_ptr": "*fp32", "Q_ptr": "*fp32",
                "M": "i32", "b_coeff": "fp32", "c_coeff": "fp32",
            },
            {"ALLOW_TF32": tf32, "BM": bm, "BK": bk, "GROUP_M": 4},
            {"num_warps": nw, "num_stages": ns},
            True,
        ))
    # B8/B9 TF32 are pre-SM90 / unaligned fallbacks (superseded on Hopper by B6/B7 Host-TMA); IEEE32 is exact unit-test path
    for bm, bk, nw, ns, tf32 in [
        (128, 64, 8, 3, True),
        (64, 64, 4, 3, True),
        (32, 32, 4, 2, False),
    ]:
        specs.append((
            f"B8:_syrk_xxt_ptr[BM{bm}_BK{bk}_tf32={int(tf32)}]",
            SR52._syrk_xxt_kernel,
            {"X_ptr": "*fp32", "S_ptr": "*fp32", "M": "i32", "N": "i32"},
            {"ALLOW_TF32": tf32, "BM": bm, "BK": bk, "GROUP_M": 4},
            {"num_warps": nw, "num_stages": ns},
            not tf32,
        ))
        specs.append((
            f"B9:_syrk_q_ss_ptr[BM{bm}_BK{bk}_tf32={int(tf32)}]",
            SR52._syrk_q_ss_kernel,
            {"S_ptr": "*fp32", "Q_ptr": "*fp32", "M": "i32", "b_coeff": "fp32", "c_coeff": "fp32"},
            {"ALLOW_TF32": tf32, "BM": bm, "BK": bk, "GROUP_M": 4},
            {"num_warps": nw, "num_stages": ns},
            not tf32,
        ))
    specs.append((
        "B10:_muon_post_ns_row_part1[16x64]",
        SR52._muon_post_ns_row_part1_kernel,
        {
            "O_ptr": "*fp32", "P_ptr": "*fp32", "V_ptr": "*fp32", "inv_v_ptr": "*fp32",
            "sc_part_ptr": "*fp64", "va_ptr": "*fp32", "bc2_ptr": "*fp32",
            "B": "i32", "M": "i32", "N": "i32", "n_cta_p1": "i32",
        },
        {"BM": 16, "BN": 64},
        {"num_warps": 4, "num_stages": 3},
        True,
    ))
    specs.append((
        "B11:_muon_post_ns_col_part1[16x64]",
        SR52._muon_post_ns_col_part1_kernel,
        {
            "O_ptr": "*fp32", "P_ptr": "*fp32", "V_ptr": "*fp32", "inv_v_ptr": "*fp32",
            "sc_part_ptr": "*fp64", "va_ptr": "*fp32", "bc2_ptr": "*fp32",
            "B": "i32", "M": "i32", "N": "i32", "n_cta_p1": "i32",
        },
        {"BM": 16, "BN": 64},
        {"num_warps": 4, "num_stages": 3},
        True,
    ))
    for is_col in (False, True):
        for has_wd in (False, True):
            specs.append((
                f"B12:_muon_post_ns_part2[col={int(is_col)},wd={int(has_wd)}]",
                SR52._muon_post_ns_part2_kernel,
                {
                    "P_ptr": "*fp32", "O_ptr": "*fp32", "inv_v_ptr": "*fp32",
                    "sc_part_ptr": "*fp64", "pn_init_ptr": "*fp32",
                    "lr_ptr": "*fp32", "fbs_ptr": "*fp32", "Out_ptr": "*bf16",
                    "wd": "fp32", "B": "i32", "M": "i32", "N": "i32", "n_cta_p1": "i32",
                },
                {"IS_COL": is_col, "HAS_WD": has_wd, "OUT_BF16": True, "ITEMS_M": 8, "BN": 512},
                {"num_warps": 4, "num_stages": 2},
                True,
            ))
    specs.append((
        "B13:_norm_preserving_part1[512x8]",
        SR52._norm_preserving_part1_kernel,
        {"P_ptr": "*fp32", "U_ptr": "*fp32", "sc_part_ptr": "*fp64", "B": "i32", "MN": "i32", "n_cta_p1": "i32"},
        {"BLOCK": 512, "ITEMS_PER_CTA": 8},
        {"num_warps": 4, "num_stages": 2},
        True,
    ))
    for has_tgt in (True, False):
        specs.append((
            f"B14:_norm_preserving_part2[tgt={int(has_tgt)}]",
            SR52._norm_preserving_part2_kernel,
            {
                "P_ptr": "*fp32", "U_ptr": "*fp32", "sc_part_ptr": "*fp64",
                "lr_ptr": "*fp32", "tgt_ptr": "*fp32", "Out_ptr": "*fp32",
                "B": "i32", "MN": "i32", "n_cta_p1": "i32",
            },
            {"HAS_TGT": has_tgt, "BLOCK": 1024, "ITEMS_PER_CTA": 4},
            {"num_warps": 4, "num_stages": 2},
            True,
        ))

    # Part C_v4 (`sr26_optim_elem.py`): all 12 entry kernels
    specs.append((
        "C1:_sr26_pack_grads_kernel[64x64]",
        SR26._sr26_pack_grads_kernel,
        {"GRAD_META_ptr": "*i64", "SLOT_META_ptr": "*i64", "TILE_OFFS_ptr": "*i32", "slot_base": "i32", "n_slots": "i32"},
        {"BLOCK_M": 64, "BLOCK_N": 64},
        {"num_warps": 8, "num_stages": 2},
        True,
    ))
    specs.append((
        "C2:_sr26_pack_grads_generic_kernel[64x64]",
        SR26._sr26_pack_grads_generic_kernel,
        {"GRAD_META_ptr": "*i64", "SLOT_META_ptr": "*i64", "TILE_OFFS_ptr": "*i32", "slot_base": "i32", "n_slots": "i32"},
        {"BLOCK_M": 64, "BLOCK_N": 64},
        {"num_warps": 8, "num_stages": 2},
        True,
    ))
    specs.append((
        "C3:_sr26_unpack_params_kernel[bf16,64x64]",
        SR26._sr26_unpack_params_kernel,
        {"UNPACK_META_ptr": "*i64", "TILE_OFFS_ptr": "*i32", "param_base": "i32", "n_params": "i32"},
        {"SRC_IS_BF16": True, "BLOCK_M": 64, "BLOCK_N": 64},
        {"num_warps": 8, "num_stages": 2},
        True,
    ))
    specs.append((
        "C4:_sr26_unpack_params_generic_kernel[bf16,64x64]",
        SR26._sr26_unpack_params_generic_kernel,
        {"UNPACK_META_ptr": "*i64", "TILE_OFFS_ptr": "*i32", "param_base": "i32", "n_params": "i32"},
        {"SRC_IS_BF16": True, "BLOCK_M": 64, "BLOCK_N": 64},
        {"num_warps": 8, "num_stages": 2},
        True,
    ))
    for is_bf16 in (True, False):
        specs.append((
            f"C5:_sr26_multi_sq_sum_stage1[bf16={int(is_bf16)}]",
            SR26._sr26_multi_sq_sum_stage1_kernel,
            {"SHARD_META_ptr": "*i64", "BLK_OFFS_ptr": "*i32", "PARTIALS_ptr": "*fp32", "shard_base": "i32", "n_shards": "i32"},
            {"IS_BF16": is_bf16, "PTR_ALIGN16": True, "BLOCK": 4096},
            {"num_warps": 8, "num_stages": 2},
            True,
        ))
    specs.append((
        "C6:_sr26_sq_sum_stage2[acc=1,clip=1]",
        SR26._sr26_sq_sum_stage2_kernel,
        {"PARTIALS_ptr": "*fp32", "n_blocks": "i32", "SQ_OUT_ptr": "*fp32", "GNORM_OUT_ptr": "*fp32", "CLIP_OUT_ptr": "*fp32", "mgn": "fp32"},
        {"ACCUMULATE": True, "WRITE_CLIP": True, "N_ITERS": 8, "BLOCK": 1024},
        {"num_warps": 4, "num_stages": 2},
        True,
    ))
    specs.append((
        "C7:_sr26_gnorm_clip_kernel",
        SR26._sr26_gnorm_clip_kernel,
        {"SQ_IN_ptr": "*fp32", "GNORM_OUT_ptr": "*fp32", "CLIP_OUT_ptr": "*fp32", "mgn": "fp32"},
        {},
        {"num_warps": 1, "num_stages": 1},
        True,
    ))
    for D in (512, 2048):
        specs.append((
            f"C8:_sr26_adamh_part1_row[D={D}]",
            SR26._sr26_adamh_part1_row_kernel,
            {
                "W_ptr": "*fp32", "G_ptr": "*bf16", "MU_ptr": "*fp32", "NU_ptr": "*fp32",
                "U_ptr": "*fp32", "ROW_SCALARS_ptr": "*fp64", "CLIP_ptr": "*fp32",
                "D": "i32", "valid_rows": "i32",
                "one_m_b1": "fp32", "one_m_b2": "fp32", "bc1": "fp32", "bc2": "fp32",
                "eps": "fp32", "row_eq_scale": "fp32", "r0_priv": "fp32", "s_eq": "i32",
            },
            {"DO_ROW_EQ": True, "HAS_PAD": True, "SINGLE_PASS": True, "N_EQ_ITERS": 1, "N_D_ITERS": 1, "BLOCK_D": D},
            {"num_warps": 8, "num_stages": 2},
            True,
        ))
    specs.append((
        "C9:_sr26_adamh_part1_reduce[4096rows]",
        SR26._sr26_adamh_part1_reduce_kernel,
        {"ROW_SCALARS_ptr": "*fp64", "OUT_SCALARS_ptr": "*fp64", "n_rows": "i32"},
        {"N_ITERS": 4, "BLOCK": 1024},
        {"num_warps": 4, "num_stages": 2},
        True,
    ))
    specs.append((
        "C10:_sr26_adamh_part2[bf16,wd=1]",
        SR26._sr26_adamh_part2_kernel,
        {
            "W_ptr": "*fp32", "U_ptr": "*fp32", "OUT_ptr": "*bf16",
            "SCALARS_ptr": "*fp64", "LR_ptr": "*fp32", "n_elem": "i32",
            "head_pn_init": "fp32", "head_wd": "fp32",
        },
        {"HAS_WD": True, "OUT_BF16": True, "BLOCK": 1024},
        {"num_warps": 4, "num_stages": 2},
        True,
    ))
    for D in (512, 2048):
        specs.append((
            f"C11:_sr26_fold_surface_inplace[D={D}]",
            SR26._sr26_fold_surface_inplace_kernel,
            {"W_ptr": "*bf16", "ROWS_ptr": "*i64", "D": "i32", "s1": "i32", "s2": "i32", "s3": "i32"},
            {"SINGLE_PASS": True, "N_ITERS": 1, "BLOCK_C": D // 2},
            {"num_warps": 4 if (D // 2) <= 512 else 8, "num_stages": 2},
            True,
        ))
    for is_vec in (True, False):
        specs.append((
            f"C12:_sr26_flat_adamw[vec={int(is_vec)}]",
            SR26._sr26_flat_adamw_kernel,
            {
                "GRAD_SLAB_ptr": "*fp32", "EXP_AVG_ptr": "*fp32", "EXP_AVG_SQ_ptr": "*fp32",
                "PARAM_META_ptr": "*i64", "TILE_OFFS_ptr": "*i32", "CLIPS_ptr": "*fp32",
                "n_params": "i32", "lr_0": "fp32", "wd_0": "fp32", "lr_1": "fp32", "wd_1": "fp32",
                "b1": "fp32", "b2": "fp32", "bc1": "fp32", "bc2": "fp32", "eps": "fp32",
            },
            {"BLOCK": 1024, "IS_VEC": is_vec},
            {"num_warps": 4, "num_stages": 2},
            True,
        ))
    return specs


def main() -> None:
    b_path = os.path.join(SUB_DIR, "sr52_muon_ns.py")
    c_path = os.path.join(SUB_DIR, "sr26_optim_elem.py")
    b_jit, b_ast_atom = check_ast_zero_atomics(b_path)
    c_jit, c_ast_atom = check_ast_zero_atomics(c_path)
    print(f"sr52_muon_ns.py    sha256={sha256_file(b_path)}  jit_defs={b_jit}  ast_atomics={b_ast_atom}")
    print(f"sr26_optim_elem.py sha256={sha256_file(c_path)}  jit_defs={c_jit}  ast_atomics={c_ast_atom}")
    assert b_jit == 16 and b_ast_atom == 0, f"Part B_v5 AST check failed: {b_jit}, {b_ast_atom}"
    assert c_jit == 12 and c_ast_atom == 0, f"Part C_v4 AST check failed: {c_jit}, {c_ast_atom}"

    target = GPUTarget("cuda", 90, 32)
    specs = build_specs()
    active_count = 0
    wgmma_host_tma = 0

    with tempfile.TemporaryDirectory() as td:
        for idx, (label, fn, sig, constexprs, opts, is_active) in enumerate(specs, 1):
            src = ASTSource(fn=fn, signature=sig, constexprs=constexprs)
            cc = triton.compile(src, target=target, options=opts)
            ptx = cc.asm["ptx"]
            cubin = cc.asm["cubin"]
            smem = int(cc.metadata.shared)
            assert smem <= 232448, f"{label}: shared={smem} exceeds H100 sm_90a limit 232448"

            ptx_atoms = PTX_ATOMIC_RE.findall(ptx)
            assert len(ptx_atoms) == 0, f"{label}: found PTX atomics/reductions: {ptx_atoms[:5]}"

            cubin_file = os.path.join(td, f"k_{idx}.cubin")
            open(cubin_file, "wb").write(cubin)

            res_cu = subprocess.run(
                [CUOBJDUMP, "--dump-resource-usage", cubin_file],
                capture_output=True, text=True, check=True,
            )
            m_cu = CU_RES_RE.search(res_cu.stdout)
            assert m_cu is not None, f"{label}: missing resource line in cuobjdump:\n{res_cu.stdout}"
            regs, stack, _, local_mem = (int(m_cu.group(i)) for i in range(1, 5))
            assert local_mem == 0, f"{label}: non-zero LOCAL={local_mem}"

            d_res = subprocess.run([NVDISASM, cubin_file], capture_output=True, text=True, check=True)
            sass = d_res.stdout
            sass_atoms = SASS_ATOMIC_RE.findall(sass)
            assert len(sass_atoms) == 0, f"{label}: found SASS atomics/reductions: {sass_atoms[:5]}"
            n_stl = len(re.findall(r"\bSTL\b", sass))
            n_ldl = len(re.findall(r"\bLDL\b", sass))

            if is_active:
                active_count += 1
                assert stack == 0 and n_stl == 0 and n_ldl == 0, (
                    f"{label}: active SM90 ladder kernel spilled! STACK={stack}, STL={n_stl}, LDL={n_ldl}"
                )

            n_wgmma = ptx.count("wgmma.mma_async")
            n_tma = ptx.count("cp.async.bulk.tensor")
            if n_wgmma > 0 and n_tma > 0:
                wgmma_host_tma += 1
            tag = "ACTIVE" if is_active else "FALLBK"
            print(
                f"[{idx:02d}/{len(specs):02d}][{tag}] PASS {label:<47s} "
                f"REG={regs:3d} STACK={stack:3d} SMEM={smem:6d}B STL/LDL={n_stl:3d}/{n_ldl:<3d} "
                f"ptx_at=0 sass_at=0 wgmma={n_wgmma:2d} tma={n_tma:2d}"
            )

    print(
        f"\nAUDIT PASS: {len(specs)}/{len(specs)} Hopper sm_90a cubins across 28/28 Area A8 Triton kernels have "
        f"0 AST atomics, 0 PTX atom/red, 0 SASS ATOM/RED, LOCAL=0; "
        f"{active_count}/{active_count} active SM90 ladder cubins have STACK=0 & 0/0 STL/LDL spills "
        f"({wgmma_host_tma}/8 Host-TMA SYRK cubins emit WGMMA + TMA bulk tensor loads)."
    )


if __name__ == "__main__":
    main()
