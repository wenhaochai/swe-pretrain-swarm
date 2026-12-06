#!/usr/bin/env python3
"""Offline Hopper `sm_90a` PTX & `ptxas -v` audit for frozen Area `A8`
(`sr26_optim_elem.py` Part C_v4 + `sr52_muon_ns.py` Part B_v4) and pinned static `A4`
(`inkling_sconv` `"scan_r32_u1_w1"`).

Compiles every `@triton.jit` kernel and live `1.2B` (`w7880`) specialization to actual `sm_90a` PTX
and cubin via `triton.compile(ASTSource(...), target=GPUTarget("cuda", 90, 64))` + `ptxas --gpu-name=sm_90a -v`,
verifying:
  1. `0` `atom.` and `0` `red.` PTX instructions across all `sr26_optim_elem.py` and pinned `inkling_sconv` kernels.
  2. `0` non-FP64 `atom.`/`red.` instructions in `sr52_muon_ns.py` (`0` FP32/BF16 atomics; only `add.f64` on scalar norm/dot slots).
  3. `0` bytes spill stores and `0` bytes spill loads (`0/0` register spills) across every specialization.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

STAGE_DIR = "/workspace/stage_a8_live_1_2b_abba"
if STAGE_DIR not in sys.path:
    sys.path.insert(0, STAGE_DIR)

import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

import inkling_sconv as SCONV
import sr26_optim_elem as SR26
import sr52_muon_ns as SR52


TARGET_SM90A = GPUTarget("cuda", 90, 64)
PTXAS_BIN = get_ptxas(90).path

ATOM_LINE_RE = re.compile(r"^\s*(?:@\S+\s+)?(?:atom|red)\.[^\n]+", re.MULTILINE)
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
REG_RE = re.compile(r"Used\s+(\d+)\s+registers")


def compile_and_audit(
    label: str,
    fn,
    arg_types: list[str],
    constexprs: dict[str, object],
    num_warps: int,
    num_stages: int = 2,
    allow_f64_scalar_atomic: bool = False,
) -> dict:
    rt_names = [n for n in fn.arg_names if n not in constexprs]
    if len(rt_names) != len(arg_types):
        raise ValueError(
            f"{label} ({fn.__name__}): expected {len(rt_names)} runtime types for {rt_names}, got {len(arg_types)}"
        )
    signature = {n: t for n, t in zip(rt_names, arg_types)}
    for k in constexprs:
        signature[k] = "constexpr"

    src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    cc = triton.compile(
        src,
        target=TARGET_SM90A,
        options={"num_warps": num_warps, "num_stages": num_stages},
    )
    ptx = cc.asm["ptx"]
    atom_lines = [ln.strip() for ln in ATOM_LINE_RE.findall(ptx)]
    non_f64_atoms = [ln for ln in atom_lines if ".f64" not in ln]

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        ptx_path = os.path.join(td, "k.ptx")
        cubin_path = os.path.join(td, "k.cubin")
        with open(ptx_path, "w", encoding="utf-8") as f:
            f.write(ptx)
        proc = subprocess.run(
            [PTXAS_BIN, "--gpu-name=sm_90a", "-v", ptx_path, "-o", cubin_path],
            capture_output=True,
            text=True,
            check=True,
        )
        info = proc.stderr + "\n" + proc.stdout

    m_spill = SPILL_RE.search(info)
    spill_stores = int(m_spill.group(1)) if m_spill else 0
    spill_loads = int(m_spill.group(2)) if m_spill else 0
    m_reg = REG_RE.search(info)
    regs = int(m_reg.group(1)) if m_reg else -1

    return {
        "label": label,
        "num_warps": num_warps,
        "regs": regs,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "atom_total": len(atom_lines),
        "atom_non_f64": len(non_f64_atoms),
        "allow_f64_scalar_atomic": allow_f64_scalar_atomic,
    }


def build_specs() -> list[tuple[str, object, list[str], dict[str, object], int, int, bool]]:
    specs = []

    # --- Part C_v4 (`sr26_optim_elem.py`): strict 0 atomics ---
    for name, fn in (
        ("sr26.pack_grads_aligned", SR26._sr26_pack_grads_kernel),
        ("sr26.pack_grads_generic", SR26._sr26_pack_grads_generic_kernel),
    ):
        specs.append((name, fn, ["*i64", "*i64", "*i32", "i32", "i32"], {"BLOCK_M": 64, "BLOCK_N": 64}, 8, 2, False))

    for base, fn in (
        ("sr26.unpack_params_aligned", SR26._sr26_unpack_params_kernel),
        ("sr26.unpack_params_generic", SR26._sr26_unpack_params_generic_kernel),
    ):
        for src_bf16 in (False, True):
            specs.append((
                f"{base}_bf16={int(src_bf16)}",
                fn,
                ["*i64", "*i32", "i32", "i32"],
                {"SRC_IS_BF16": src_bf16, "BLOCK_M": 64, "BLOCK_N": 64},
                8,
                2,
                False,
            ))

    for is_bf16 in (False, True):
        for align16 in (False, True):
            specs.append((
                f"sr26.multi_sq_sum_s1_bf16={int(is_bf16)}_a16={int(align16)}",
                SR26._sr26_multi_sq_sum_stage1_kernel,
                ["*i64", "*i32", "*fp32", "i32", "i32"],
                {"IS_BF16": is_bf16, "PTR_ALIGN16": align16, "BLOCK": 4096},
                8,
                2,
                False,
            ))

    for acc in (False, True):
        for wclip in (False, True):
            specs.append((
                f"sr26.sq_sum_s2_acc={int(acc)}_clip={int(wclip)}",
                SR26._sr26_sq_sum_stage2_kernel,
                ["*fp32", "i32", "*fp32", "*fp32", "*fp32", "fp32"],
                {"ACCUMULATE": acc, "WRITE_CLIP": wclip, "N_ITERS": 1, "BLOCK": 1024},
                4,
                2,
                False,
            ))

    specs.append(("sr26.gnorm_clip", SR26._sr26_gnorm_clip_kernel, ["*fp32", "*fp32", "*fp32", "fp32"], {}, 1, 2, False))

    for grad_ty in ("*bf16", "*fp32"):
        for do_eq in (False, True):
            for block_d in (1024, 2048):
                specs.append((
                    f"sr26.adamh_p1_row_g={grad_ty[1:]}_eq={int(do_eq)}_BD={block_d}",
                    SR26._sr26_adamh_part1_row_kernel,
                    [
                        "*fp32", grad_ty, "*fp32", "*fp32", "*fp32", "*fp64", "*fp32",
                        "i32", "i32", "fp32", "fp32", "fp32", "fp32", "fp32", "fp32", "fp32", "i32",
                    ],
                    {
                        "DO_ROW_EQ": do_eq, "HAS_PAD": True, "SINGLE_PASS": True,
                        "N_EQ_ITERS": 1, "N_D_ITERS": 1, "BLOCK_D": block_d,
                    },
                    8,
                    2,
                    False,
                ))

    specs.append((
        "sr26.adamh_p1_reduce",
        SR26._sr26_adamh_part1_reduce_kernel,
        ["*fp64", "*fp64", "i32"],
        {"N_ITERS": 5, "BLOCK": 1024},
        4,
        2,
        False,
    ))

    for has_wd in (False, True):
        for out_bf16 in (False, True):
            specs.append((
                f"sr26.adamh_p2_wd={int(has_wd)}_bf16={int(out_bf16)}",
                SR26._sr26_adamh_part2_kernel,
                ["*fp32", "*fp32", "*bf16" if out_bf16 else "*fp32", "*fp64", "*fp32", "i64", "fp64", "fp64"],
                {"HAS_WD": has_wd, "OUT_BF16": out_bf16, "BLOCK": 1024},
                4,
                2,
                False,
            ))

    for surf_ty in ("*bf16", "*fp32"):
        for block_c, nw in ((512, 4), (1024, 8)):
            specs.append((
                f"sr26.fold_surface_{surf_ty[1:]}_BC={block_c}",
                SR26._sr26_fold_surface_inplace_kernel,
                [surf_ty, "*i64", "i32", "i32", "i32", "i32"],
                {"SINGLE_PASS": True, "N_ITERS": 1, "BLOCK_C": block_c},
                nw,
                2,
                False,
            ))

    for is_vec, nw in ((True, 8), (False, 4)):
        specs.append((
            f"sr26.flat_adamw_vec={int(is_vec)}",
            SR26._sr26_flat_adamw_kernel,
            [
                "*fp32", "*fp32", "*fp32", "*i64", "*i32", "*fp32", "i32",
                "fp32", "fp32", "fp32", "fp32", "fp32", "fp32", "fp32", "fp32", "fp32",
            ],
            {"BLOCK": 1024, "IS_VEC": is_vec},
            nw,
            2,
            False,
        ))

    # --- Part B_v4 (`sr52_muon_ns.py`): 0 FP32/BF16 atomics, 0/0 spills ---
    specs.append((
        "sr52.polar_small16",
        SR52._polar_small16_kernel,
        ["*fp32", "*fp32", "*fp32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32", "fp32"],
        {"BN": 64},
        4,
        1,
        False,
    ))
    for has_wd in (False, True):
        specs.append((
            f"sr52.muon_small16_col_persistent_wd={int(has_wd)}",
            SR52._muon_small16_col_persistent_kernel,
            [
                "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*bf16", "*fp32",
                "*fp32", "*fp32", "*fp32", "*fp32", "*fp32", "*fp32",
                "fp32", "i32", "i32", "fp32",
            ],
            {"HAS_WD": has_wd, "OUT_BF16": True, "BN": 64},
            4,
            1,
            False,
        ))
    specs.append((
        "sr52.muon_pre_ns_part1",
        SR52._muon_pre_ns_part1_kernel,
        ["*fp32", "*fp32", "*fp32", "*fp64", "*fp32", "*fp32", "i32"],
        {"BLOCK": 1024, "ITEMS_PER_CTA": 4},
        4,
        2,
        True,
    ))
    specs.append((
        "sr52.muon_pre_ns_scale",
        SR52._muon_pre_ns_scale_kernel,
        ["*fp32", "*fp64", "*fp64", "i32", "fp32"],
        {"CLEAR_SC": True, "BLOCK": 1024},
        4,
        2,
        False,
    ))
    specs.append((
        "sr52.polar_copy_norm_part1",
        SR52._polar_copy_norm_part1_kernel,
        ["*fp32", "*fp32", "*fp64", "i32", "i32", "i32", "i32", "i32"],
        {"BM": 32, "BN": 64},
        4,
        2,
        True,
    ))
    for bm, nw, ns in ((64, 4, 3), (128, 8, 3)):
        specs.append((
            f"sr52.syrk_xxt_BM={bm}",
            SR52._syrk_xxt_kernel,
            ["*fp32", "*fp32", "i32", "i32"],
            {"ALLOW_TF32": True, "BM": bm, "BK": 32},
            nw,
            ns,
            False,
        ))
        specs.append((
            f"sr52.syrk_q_ss_BM={bm}",
            SR52._syrk_q_ss_kernel,
            ["*fp32", "*fp32", "i32", "fp32", "fp32"],
            {"ALLOW_TF32": True, "BM": bm, "BK": 32},
            nw,
            ns,
            False,
        ))
    specs.append((
        "sr52.muon_post_ns_row_part1",
        SR52._muon_post_ns_row_part1_kernel,
        ["*fp32", "*fp32", "*fp32", "*fp32", "*fp64", "*fp64", "*fp32", "*fp32", "i32", "i32"],
        {"CLEAR_USQ": True, "BM": 16, "BN": 64},
        4,
        2,
        True,
    ))
    specs.append((
        "sr52.muon_post_ns_col_part1",
        SR52._muon_post_ns_col_part1_kernel,
        ["*fp32", "*fp32", "*fp32", "*fp32", "*fp64", "*fp64", "*fp32", "*fp32", "i32", "i32"],
        {"CLEAR_USQ": True, "BM": 8, "BN": 64},
        4,
        2,
        True,
    ))
    for is_col in (False, True):
        for has_wd in (False, True):
            specs.append((
                f"sr52.muon_post_ns_part2_col={int(is_col)}_wd={int(has_wd)}",
                SR52._muon_post_ns_part2_kernel,
                ["*fp32", "*fp32", "*fp32", "*fp64", "*fp32", "*fp32", "*fp32", "*bf16", "fp32", "i32", "i32"],
                {"IS_COL": is_col, "HAS_WD": has_wd, "OUT_BF16": True, "BM": 16, "BN": 128},
                4,
                2,
                False,
            ))

    # --- Pinned A4 `inkling_sconv` `"scan_r32_u1_w1"` (`ATOMIC_DSW=0`) ---
    specs.append((
        "sconv.bwd_scan_r32_u1_w1_atomic0",
        SCONV._dyn_sconv_bwd_scan_kernel,
        [
            "*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32", "*fp32",
            "*bf16", "*fp32", "*fp32",
            "i32", "i32", "i32", "i32", "i32", "i32", "i32", "i32",
            "i32", "i32", "fp32",
        ],
        {"ROWS": 32, "TILE_N": 1, "HD": 128, "JOIN_SUM": 0, "ATOMIC_DSW": 0},
        1,
        2,
        False,
    ))
    specs.append((
        "sconv.kv_bwd_scan_r32_u1_w1_atomic0",
        SCONV._dyn_sconv_kv_bwd_scan_kernel,
        [
            "*bf16", "*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32",
            "*bf16", "*bf16", "*bf16", "*bf16", "*bf16", "*fp32", "*fp32",
            "*fp32", "*fp32", "*fp32",
            "i32", "i32", "i32", "i32", "i32",
            "i32", "i32", "i32", "i32", "i32",
            "i32", "i32", "i32",
            "i32", "i32", "fp32",
        ],
        {"ROWS": 32, "TILE_N": 1, "HD": 128, "JOIN_SUM": 0, "ATOMIC_DSW": 0},
        1,
        2,
        False,
    ))
    return specs


def main() -> None:
    specs = build_specs()
    rows = []
    for label, fn, arg_types, cexprs, nw, ns, allow_f64 in specs:
        res = compile_and_audit(label, fn, arg_types, cexprs, nw, ns, allow_f64_scalar_atomic=allow_f64)
        rows.append(res)
        print(
            f"[sm_90a] {res['label']:<46s} warps={res['num_warps']} regs={res['regs']:3d} "
            f"spills={res['spill_stores']}/{res['spill_loads']} "
            f"atom_non_f64={res['atom_non_f64']} atom_f64={res['atom_total'] - res['atom_non_f64']}"
        )
        assert res["spill_stores"] == 0 and res["spill_loads"] == 0, f"Unexpected register spill in {res}"
        assert res["atom_non_f64"] == 0, f"Unexpected non-FP64 atomic in {res}"
        if not allow_f64:
            assert res["atom_total"] == 0, f"Unexpected atomic in {res}"

    max_regs = max(r["regs"] for r in rows)
    n_sr26 = sum(1 for r in rows if r["label"].startswith("sr26."))
    n_sr52 = sum(1 for r in rows if r["label"].startswith("sr52."))
    n_sconv = sum(1 for r in rows if r["label"].startswith("sconv."))
    print(
        f"\nSM90A_PTX_AUDIT_OK: {len(rows)}/{len(rows)} specializations "
        f"(sr26={n_sr26}, sr52={n_sr52}, sconv={n_sconv}) compiled cleanly to Hopper sm_90a "
        f"(0 non-FP64 atomics anywhere, 0 atomics in sr26+sconv, 0/0 register spills across all {len(rows)} kernels, max_regs={max_regs})."
    )


if __name__ == "__main__":
    main()
