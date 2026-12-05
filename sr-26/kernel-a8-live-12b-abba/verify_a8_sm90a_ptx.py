#!/usr/bin/env python3
"""Offline Hopper `sm_90a` PTX & `ptxas -v` audit for frozen Area `A8` Part C (`sr26_optim_elem.py`)
and pinned static `A4` (`inkling_sconv` `"scan_r32_u1_w1"`).

Compiles every `@triton.jit` kernel and live `1.2B` (`w7880`) specialization to actual `sm_90a` PTX
and cubin via `triton.compile(ASTSource(...), target=GPUTarget("cuda", 90, 64))` + `ptxas --gpu-name=sm_90a -v`,
verifying:
  1. `0` `atom.` and `0` `red.` PTX instructions across all `sr26_optim_elem.py` and pinned `inkling_sconv` kernels.
  2. `0` bytes spill stores and `0` bytes spill loads (`0/0` register spills) across every specialization.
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


TARGET_SM90A = GPUTarget("cuda", 90, 64)
PTXAS_BIN = get_ptxas(90).path

ATOM_RE = re.compile(r"^\s*(?:@\S+\s+)?(atom|red)\.", re.MULTILINE)
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
REG_RE = re.compile(r"Used\s+(\d+)\s+registers")


def compile_and_audit(
    label: str,
    fn,
    arg_types: list[str],
    constexprs: dict[str, object],
    num_warps: int,
    num_stages: int = 2,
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
    atom_hits = ATOM_RE.findall(ptx)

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
        "atom_or_red_ops": len(atom_hits),
    }


def build_specs() -> list[tuple[str, object, list[str], dict[str, object], int, int]]:
    specs = []

    # 1-2. Pack grads (aligned & generic): (meta_ptr, grad_ptrs_ptr, tile_offs_ptr, n_entries, total_tiles)
    for name, fn in (
        ("pack_grads_aligned", SR26._sr26_pack_grads_kernel),
        ("pack_grads_generic", SR26._sr26_pack_grads_generic_kernel),
    ):
        specs.append((
            name,
            fn,
            ["*i64", "*i64", "*i32", "i32", "i32"],
            {"BLOCK_M": 64, "BLOCK_N": 64},
            8,
            2,
        ))

    # 3-4. Unpack params (aligned & generic x BF16/FP32): (meta_ptr, tile_offs_ptr, n_entries, total_tiles)
    for base, fn in (
        ("unpack_params_aligned", SR26._sr26_unpack_params_kernel),
        ("unpack_params_generic", SR26._sr26_unpack_params_generic_kernel),
    ):
        for src_bf16 in (False, True):
            specs.append((
                f"{base}_bf16={int(src_bf16)}",
                fn,
                ["*i64", "*i32", "i32", "i32"],
                {"SRC_IS_BF16": src_bf16, "BLOCK_M": 64, "BLOCK_N": 64},
                8,
                2,
            ))

    # 5. Multi sq-sum stage1: (meta_ptr, block_offs_ptr, partials_ptr, n_tensors, total_blocks)
    for is_bf16 in (False, True):
        for align16 in (False, True):
            specs.append((
                f"multi_sq_sum_stage1_bf16={int(is_bf16)}_a16={int(align16)}",
                SR26._sr26_multi_sq_sum_stage1_kernel,
                ["*i64", "*i32", "*fp32", "i32", "i32"],
                {"IS_BF16": is_bf16, "PTR_ALIGN16": align16, "BLOCK": 4096},
                8,
                2,
            ))

    # 6. Sq-sum stage2: (partials_ptr, n_partials, out_sq_ptr, out_gnorm_ptr, out_clip_ptr, max_grad_norm)
    for acc in (False, True):
        for wclip in (False, True):
            specs.append((
                f"sq_sum_stage2_acc={int(acc)}_clip={int(wclip)}",
                SR26._sr26_sq_sum_stage2_kernel,
                ["*fp32", "i32", "*fp32", "*fp32", "*fp32", "fp32"],
                {"ACCUMULATE": acc, "WRITE_CLIP": wclip, "N_ITERS": 1, "BLOCK": 1024},
                4,
                2,
            ))

    # 7. Gnorm clip scalar kernel: (sq_ptr, out_gnorm_ptr, out_clip_ptr, max_grad_norm)
    specs.append((
        "gnorm_clip",
        SR26._sr26_gnorm_clip_kernel,
        ["*fp32", "*fp32", "*fp32", "fp32"],
        {},
        1,
        2,
    ))

    # 8. AdamH part1 row kernel across live 1.2B D=2048 (and 1024) x BF16/FP32 grad x RowEq
    for grad_ty in ("*bf16", "*fp32"):
        for do_eq in (False, True):
            for block_d in (1024, 2048):
                specs.append((
                    f"adamh_part1_row_g={grad_ty[1:]}_eq={int(do_eq)}_BD={block_d}",
                    SR26._sr26_adamh_part1_row_kernel,
                    [
                        "*fp32",
                        grad_ty,
                        "*fp32",
                        "*fp32",
                        "*fp32",
                        "*fp64",
                        "*fp32",
                        "i32",
                        "i32",
                        "fp32",
                        "fp32",
                        "fp32",
                        "fp32",
                        "fp32",
                        "fp32",
                        "fp32",
                        "i32",
                    ],
                    {
                        "DO_ROW_EQ": do_eq,
                        "HAS_PAD": True,
                        "SINGLE_PASS": True,
                        "N_EQ_ITERS": 1,
                        "N_D_ITERS": 1,
                        "BLOCK_D": block_d,
                    },
                    8,
                    2,
                ))

    # 9. AdamH part1 reduce kernel
    specs.append((
        "adamh_part1_reduce",
        SR26._sr26_adamh_part1_reduce_kernel,
        ["*fp64", "*fp64", "i32"],
        {"N_ITERS": 5, "BLOCK": 1024},
        4,
        2,
    ))

    # 10. AdamH part2 kernel
    for has_wd in (False, True):
        for out_bf16 in (False, True):
            specs.append((
                f"adamh_part2_wd={int(has_wd)}_bf16={int(out_bf16)}",
                SR26._sr26_adamh_part2_kernel,
                ["*fp32", "*fp32", "*bf16" if out_bf16 else "*fp32", "*fp64", "*fp32", "i64", "fp64", "fp64"],
                {"HAS_WD": has_wd, "OUT_BF16": out_bf16, "BLOCK": 1024},
                4,
                2,
            ))

    # 11. Fold surface inplace kernel (1.2B D=2048 -> C=1024 with BF16, plus 512)
    for surf_ty in ("*bf16", "*fp32"):
        for block_c, nw in ((512, 4), (1024, 8)):
            specs.append((
                f"fold_surface_inplace_{surf_ty[1:]}_BC={block_c}",
                SR26._sr26_fold_surface_inplace_kernel,
                [surf_ty, "*i64", "i32", "i32", "i32", "i32"],
                {"SINGLE_PASS": True, "N_ITERS": 1, "BLOCK_C": block_c},
                nw,
                2,
            ))

    # 12. Flat AdamW kernel (vec4 & scalar tails)
    for is_vec, nw in ((True, 8), (False, 4)):
        specs.append((
            f"flat_adamw_vec={int(is_vec)}",
            SR26._sr26_flat_adamw_kernel,
            [
                "*fp32",
                "*fp32",
                "*fp32",
                "*i64",
                "*i32",
                "*fp32",
                "i32",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
                "fp32",
            ],
            {"BLOCK": 1024, "IS_VEC": is_vec},
            nw,
            2,
        ))

    # 13-14. Pinned A4 `inkling_sconv` `"scan_r32_u1_w1"` (`ROWS=32, TILE_N=1, nw=1, ns=2, ATOMIC_DSW=0`)
    specs.append((
        "inkling_sconv_bwd_scan_r32_u1_w1_atomic0",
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
    ))
    specs.append((
        "inkling_sconv_kv_bwd_scan_r32_u1_w1_atomic0",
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
    ))
    return specs


def main() -> None:
    specs = build_specs()
    rows = []
    for label, fn, arg_types, cexprs, nw, ns in specs:
        res = compile_and_audit(label, fn, arg_types, cexprs, nw, ns)
        rows.append(res)
        print(
            f"[sm_90a] {res['label']:<46s} warps={res['num_warps']} regs={res['regs']:3d} "
            f"spills={res['spill_stores']}/{res['spill_loads']} atom_or_red={res['atom_or_red_ops']}"
        )
        assert res["atom_or_red_ops"] == 0, f"Unexpected atomic/red op in {res}"
        assert res["spill_stores"] == 0 and res["spill_loads"] == 0, f"Unexpected register spill in {res}"

    max_regs = max(r["regs"] for r in rows)
    print(
        f"\nSM90A_PTX_AUDIT_OK: {len(rows)}/{len(rows)} specializations compiled cleanly to Hopper sm_90a "
        f"(0 atom/red instructions, 0/0 register spills, max_regs={max_regs})."
    )


if __name__ == "__main__":
    main()
