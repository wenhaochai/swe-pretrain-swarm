#!/usr/bin/env python3
"""Offline Hopper `sm_90a` PTX & `ptxas -v` audit for Area A9 Part C v3.1 (`sr36_zero1_adam.py`).

Compiles all 3 `@triton.jit` kernels (`_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`,
`_sr36_clipped_adamw_2group_kernel`) across all 4 official Inkling 2 ladder shapes (`130M`, `300M`, `520M`, `1.2B`)
to actual `sm_90a` PTX + cubin via `triton.compile(ASTSource(...), target=GPUTarget("cuda", 90, 64))` and
`ptxas --gpu-name=sm_90a -v`, verifying:
  1. `0` `atom.` and `0` `red.` PTX instructions across every specialization.
  2. `0` bytes spill stores and `0` bytes spill loads (`0/0` register spills) across every specialization.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

STAGE_DIR = "/workspace/a9_v94_gda2_sac"
if STAGE_DIR not in sys.path:
    sys.path.insert(0, STAGE_DIR)

import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

import sr36_zero1_adam as SR36

TARGET_SM90A = GPUTarget("cuda", 90, 64)
PTXAS_BIN = get_ptxas(90).path
NVIDIA_BIN_DIR = os.path.dirname(PTXAS_BIN)
CUOBJDUMP_BIN = os.path.join(NVIDIA_BIN_DIR, "cuobjdump")
NVDISASM_BIN = os.path.join(NVIDIA_BIN_DIR, "nvdisasm")

ATOM_RE = re.compile(r"^\s*(?:@\S+\s+)?(atom|red)\.", re.MULTILINE)
SASS_ATOM_RE = re.compile(r"\b(ATOM|ATOMG|ATOMS|RED|REDG)(?:\.[A-Z0-9_]+)*\b")
SASS_SPILL_RE = re.compile(r"\b(STL|LDL)(?:\.[A-Z0-9_]+)*\b")
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
REG_RE = re.compile(r"Used\s+(\d+)\s+registers")


def compile_and_audit(
    label: str,
    fn,
    arg_types: list[str],
    constexprs: dict[str, object],
    num_warps: int = 4,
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
        sass_proc = subprocess.run(
            [CUOBJDUMP_BIN, "--dump-sass", cubin_path],
            capture_output=True,
            text=True,
            check=True,
        )
        disasm_proc = subprocess.run(
            [NVDISASM_BIN, cubin_path],
            capture_output=True,
            text=True,
            check=True,
        )
    ptxas_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    sass_text = (sass_proc.stdout or "") + "\n" + (disasm_proc.stdout or "")
    sass_atoms = SASS_ATOM_RE.findall(sass_text)
    sass_spills = SASS_SPILL_RE.findall(sass_text)
    spills = SPILL_RE.findall(ptxas_log)
    regs = REG_RE.findall(ptxas_log)
    spill_stores = sum(int(a) for a, _ in spills)
    spill_loads = sum(int(b) for _, b in spills)
    reg_cnt = int(regs[0]) if regs else -1

    assert len(atom_hits) == 0, f"{label}: unexpected PTX atomics/reductions {atom_hits}"
    assert len(sass_atoms) == 0, f"{label}: unexpected SASS atomics/reductions {sass_atoms}"
    assert len(sass_spills) == 0, f"{label}: unexpected SASS local-mem spills {sass_spills}"
    assert spill_stores == 0 and spill_loads == 0, f"{label}: spills=({spill_stores}, {spill_loads})"
    return {
        "label": label,
        "regs": reg_cnt,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "atoms": len(atom_hits),
        "sass_atoms": len(sass_atoms),
        "sass_spills": len(sass_spills),
    }


def main() -> int:
    # 4 official Inkling 2 ladder shapes (V ~ 65536, world = 8 => emb_per_rank = 8192)
    shapes = [
        ("130M", 512),
        ("300M", 768),
        ("520M", 1024),
        ("1.2B", 2048),
    ]
    results = []
    results.append(
        compile_and_audit(
            "reduce_partials_2group",
            SR36._sr36_reduce_partials_2group_kernel,
            ["*fp64", "*fp64", "i32", "i32"],
            {"BLOCK_RED": 512},
            num_warps=4,
        )
    )
    for name, d_hid in shapes:
        emb_sh_numel = 8192 * d_hid
        n_tiles_emb = (emb_sh_numel + 8192 - 1) // 8192
        n_upd_emb = (emb_sh_numel + 1024 - 1) // 1024
        results.append(
            compile_and_audit(
                f"partial_sq_2group[{name}]",
                SR36._sr36_partial_sq_2group_kernel,
                ["*fp32", "*fp32", "*fp64", "i32", "i32"],
                {"N_TILES_EMB": n_tiles_emb, "TILE": 8192, "BLOCK": 1024},
                num_warps=4,
            )
        )
        for write_step in (True, False):
            results.append(
                compile_and_audit(
                    f"clipped_adamw_2group[{name},write_step={write_step}]",
                    SR36._sr36_clipped_adamw_2group_kernel,
                    [
                        "*fp64", "*fp32", "*fp32", "*fp32", "fp32", "fp32",
                        "*fp32", "*fp32", "*fp32", "*fp32", "i32", "fp32", "fp32", "fp32",
                        "*fp32", "*fp32", "*fp32", "*fp32", "i32", "fp32", "fp32",
                        "fp32", "fp32", "fp32", "fp32", "fp32", "fp32",
                    ],
                    {
                        "N_UPD_EMB": n_upd_emb,
                        "HAS_N2D": True,
                        "WRITE_STEP_GPU": write_step,
                        "BLOCK_UPD": 1024,
                    },
                    num_warps=4,
                )
            )

    for r in results:
        print(
            f"  [PASS] {r['label']:<46s} regs={r['regs']:3d}  spills={r['spill_stores']}/{r['spill_loads']}  "
            f"ptx_atoms={r['atoms']}  sass_atoms={r['sass_atoms']}  sass_stl_ldl={r['sass_spills']}"
        )
    print(f"SR36_SM90A_PTX_SASS_AUDIT_OK: {len(results)}/{len(results)} specializations (0 PTX/SASS atoms, 0 spills)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
