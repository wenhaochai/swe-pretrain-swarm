"""Offline SM90 (Hopper H100) cubin compilation & cuobjdump register/spill audit for sr-56 Inkling kernels."""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import inkling_dyn_sconv as DS
import inkling_msg_gate as MG

assert os.environ.get("TRITON_INTERPRET") != "1", "Run sm90_compile.py without TRITON_INTERPRET=1"

TGT = GPUTarget("cuda", 90, 32)
CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin/cuobjdump")


def compile_and_audit(fn, sig: dict, consts: dict, num_warps: int = 4, num_stages: int = 2) -> dict:
    src = ASTSource(fn=fn, signature=sig, constexprs=consts)
    ck = triton.compile(src, target=TGT, options={"num_warps": num_warps, "num_stages": num_stages})
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
        tf.write(ck.asm["cubin"])
        cubin_path = tf.name
    try:
        out = subprocess.run([CUOBJDUMP, "-res-usage", cubin_path], capture_output=True, text=True, check=True).stdout
    finally:
        os.remove(cubin_path)
    regs = [int(x) for x in re.findall(r"REG:(\d+)", out)]
    stacks = [int(x) for x in re.findall(r"STACK:(\d+)", out)]
    locals_ = [int(x) for x in re.findall(r"LOCAL:(\d+)", out)]
    assert regs and stacks, f"Failed to parse cuobjdump output:\n{out}"
    max_reg = max(regs)
    max_stack = max(stacks)
    max_local = max(locals_) if locals_ else 0
    assert max_stack == 0 and max_local == 0, (
        f"SPILL DETECTED in {fn.__name__} {consts}: REG={max_reg}, STACK={max_stack}, LOCAL={max_local}"
    )
    rec = {
        "kernel": fn.__name__,
        "constexprs": consts,
        "dtypes": {k: v for k, v in sig.items() if v.startswith("*")},
        "num_warps": num_warps,
        "num_stages": num_stages,
        "n_regs_triton": getattr(ck, "n_regs", None),
        "reg_cuobjdump": max_reg,
        "stack_bytes": max_stack,
        "local_bytes": max_local,
        "shared_bytes": int(ck.metadata.shared),
    }
    print(
        f"PASS {fn.__name__:36s} {str(consts):58s} REG:{max_reg:3d} STACK:{max_stack} LOCAL:{max_local} SHMEM:{ck.metadata.shared}",
        flush=True,
    )
    return rec


def main():
    records = []

    # 1. inkling_dyn_sconv kernels across HD in {32, 64, 128}, HAS_DOC_START in {False, True}, bf16 & fp32
    for dt in ("bf16", "fp32"):
        p = f"*{dt}"
        for hd in (32, 64, 128):
            bhd = min(64, max(16, triton.next_power_of_2(hd)))
            for has_ds in (False, True):
                consts = {"KV": 4, "HD": hd, "HAS_DOC_START": has_ds, "BLOCK_N": 32, "BLOCK_HD": bhd}
                sig_fwd = {
                    "X": p, "DYN_W": "*fp32", "ST_W": "*fp32",
                    "SAME1": "*fp32", "SAME2": "*fp32", "SAME3": "*fp32",
                    "DOC_START": "*i32", "OUT": p, "N": "i32",
                    **{k: "constexpr" for k in consts},
                }
                records.append(compile_and_audit(DS._dyn_sconv_fwd_kernel, sig_fwd, consts, num_warps=8, num_stages=1))

                sig_bwd = {
                    "GY": p, "X": p, "DYN_W": "*fp32", "ST_W": "*fp32",
                    "SAME1": "*fp32", "SAME2": "*fp32", "SAME3": "*fp32",
                    "DOC_START": "*i32", "DX": p, "D_DYN_PART": "*fp32", "D_ST_PART": "*fp32", "N": "i32",
                    **{k: "constexpr" for k in consts},
                }
                records.append(compile_and_audit(DS._dyn_sconv_bwd_kernel, sig_bwd, consts, num_warps=8, num_stages=1))

    # 2. inkling_msg_gate RMSNorm & blend kernels across D in {64, 512, 768, 1024, 1280}, R in {16, 32}
    for dt in ("bf16", "fp32"):
        p = f"*{dt}"
        for D in (64, 512, 768, 1024, 1280):
            bd_rn = max(16, triton.next_power_of_2(D))
            c_rn = {"D": D, "BLOCK_D": bd_rn}
            records.append(compile_and_audit(
                MG._single_rmsnorm_bf16_fwd_kernel,
                {"X": p, "Y_BF16": "*bf16", "RSTD": "*fp32", "N": "i32", "D": "constexpr", "eps": "fp32", "BLOCK_D": "constexpr"},
                c_rn, num_warps=4, num_stages=1,
            ))
            for is_cat in (False, True):
                c_rn2 = {"D": D, "BLOCK_D": bd_rn, "IS_CAT": is_cat}
                records.append(compile_and_audit(
                    MG._dual_rmsnorm_bf16_fwd_kernel,
                    {"H": p, "M_PTR": "*bf16", "NH": "*bf16", "NM": "*bf16", "RSTD_H": "*fp32", "RSTD_M": "*fp32",
                     "N": "i32", "D": "constexpr", "eps": "fp32", "BLOCK_D": "constexpr", "IS_CAT": "constexpr"},
                    c_rn2, num_warps=4, num_stages=1,
                ))
                records.append(compile_and_audit(
                    MG._dual_rmsnorm_bwd_add_kernel,
                    {"DNH": "*bf16", "DNM": "*bf16", "H": p, "M_PTR": "*bf16", "RSTD_H": "*fp32", "RSTD_M": "*fp32",
                     "DH_DIR": "*fp32", "DM_DIR": "*fp32", "OUT_DH": p, "OUT_DM": "*bf16",
                     "N": "i32", "D": "constexpr", "BLOCK_D": "constexpr", "IS_CAT": "constexpr"},
                    c_rn2, num_warps=4, num_stages=1,
                ))

        for R in (16, 32):
            br = max(16, triton.next_power_of_2(R))
            c_bl = {"R": R, "BLOCK_N": 32, "BLOCK_D": 64, "BLOCK_R": br}
            records.append(compile_and_audit(
                MG._msggate_blend_fwd_kernel,
                {"H": p, "M_PTR": "*bf16", "G": "*fp32", "WF": "*fp32", "WM": "*fp32", "OUT": "*fp32",
                 "N": "i32", "D": "i32", **{k: "constexpr" for k in c_bl}},
                c_bl, num_warps=8, num_stages=1,
            ))
            records.append(compile_and_audit(
                MG._msggate_blend_bwd_kernel,
                {"DY": "*fp32", "H": p, "M_PTR": "*bf16", "G": "*fp32", "WF": "*fp32", "WM": "*fp32",
                 "DH_DIR": "*fp32", "DM_DIR": "*fp32", "DG_PART": "*fp32", "DWF_PART": "*fp32", "DWM_PART": "*fp32",
                 "N": "i32", "D": "i32", **{k: "constexpr" for k in c_bl}},
                c_bl, num_warps=8, num_stages=1,
            ))
            for add_dh in (False, True):
                c_tile_b = {**c_bl, "ADD_DH_DIR": add_dh}
                records.append(compile_and_audit(
                    MG._msggate_blend_ln_tile_bwd_kernel,
                    {"DOUT": "*bf16", "H": p, "M_PTR": "*bf16", "G": "*fp32", "WF": "*fp32", "WM": "*fp32",
                     "LN_W": "*fp32", "RSTD_Y": "*fp32", "C_ROW": "*fp32",
                     "DH_DIR": "*fp32", "DM_DIR": "*fp32", "DG_PART": "*fp32", "DWF_PART": "*fp32", "DWM_PART": "*fp32",
                     "N": "i32", "D": "i32", **{k: "constexpr" for k in c_tile_b}},
                    c_tile_b, num_warps=8, num_stages=1,
                ))
            c_ln = {"R": R, "BLOCK_N": 16, "BLOCK_D": 32, "BLOCK_R": br}
            records.append(compile_and_audit(
                MG._msggate_blend_rmsnorm_fwd_kernel,
                {"H": p, "M_PTR": "*bf16", "G": "*fp32", "WF": "*fp32", "WM": "*fp32", "LN_W": "*fp32",
                 "OUT": "*bf16", "RSTD_Y": "*fp32", "N": "i32", "D": "i32", "eps": "fp32",
                 **{k: "constexpr" for k in c_ln}},
                c_ln, num_warps=4, num_stages=1,
            ))
            records.append(compile_and_audit(
                MG._msggate_rmsnorm_c_dln_kernel,
                {"DOUT": "*bf16", "H": p, "M_PTR": "*bf16", "G": "*fp32", "WF": "*fp32", "WM": "*fp32",
                 "LN_W": "*fp32", "RSTD_Y": "*fp32", "C_ROW": "*fp32", "DLN_PART": "*fp32", "N": "i32", "D": "i32",
                 **{k: "constexpr" for k in c_ln}},
                c_ln, num_warps=4, num_stages=1,
            ))

    summary = {
        "target": "sm_90 (GPUTarget('cuda', 90, 32))",
        "total_specializations": len(records),
        "max_reg_cuobjdump": max(r["reg_cuobjdump"] for r in records),
        "max_stack_bytes": max(r["stack_bytes"] for r in records),
        "max_local_bytes": max(r["local_bytes"] for r in records),
        "max_shared_bytes": max(r["shared_bytes"] for r in records),
        "records": records,
    }
    out_path = HERE / "sm90_cubin_report.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\nALL {len(records)} SM90 CUBIN SPECIALIZATIONS PASSED ZERO-SPILL AUDIT "
        f"(max REG={summary['max_reg_cuobjdump']}, max SHMEM={summary['max_shared_bytes']} B, STACK=0, LOCAL=0).",
        flush=True,
    )


if __name__ == "__main__":
    main()
