#!/usr/bin/env python3
"""Offline SM90a cubin register, occupancy & SASS spill (STL/LDL) audit for Unified Area A4 Wave-2."""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else "/workspace/a4_joint_v6_merge")

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

import inkling_static_sconv as PA
import inkling_sconv as PB

TARGET = GPUTarget(backend="cuda", arch=90, warp_size=32)
BIN_DIR = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
CUOBJDUMP = os.path.join(BIN_DIR, "cuobjdump")
NVDISASM = os.path.join(BIN_DIR, "nvdisasm")


def compile_spec(fn, sig: dict, constexprs: dict, nw: int, ns: int, label: str, mr: int = 0):
    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs)
    opts = {"num_warps": nw, "num_stages": ns}
    if mr:
        opts["maxnreg"] = mr
    cc = triton.compiler.compile(src, target=TARGET, options=opts)
    cubin = cc.asm["cubin"]
    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as f:
        f.write(cubin)
        cpath = f.name
    try:
        res_out = subprocess.check_output([CUOBJDUMP, "--dump-resource-usage", cpath], text=True)
        sass_out = subprocess.check_output([NVDISASM, cpath], text=True)
    finally:
        os.unlink(cpath)

    m_reg = re.search(r"REG:(\d+)", res_out)
    m_stk = re.search(r"STACK:(\d+)", res_out)
    m_lmem = re.search(r"LOCAL:(\d+)", res_out)
    n_regs = int(m_reg.group(1)) if m_reg else -1
    n_stk = int(m_stk.group(1)) if m_stk else 0
    n_lmem = int(m_lmem.group(1)) if m_lmem else 0
    stl = len(re.findall(r"\bSTL\b", sass_out))
    ldl = len(re.findall(r"\bLDL\b", sass_out))
    smem_b = cc.metadata.shared
    # H100 SM has 65536 regs/SM, max 64 warps/SM, max 32 CTAs/SM
    regs_per_cta = ((n_regs * nw * 32 + 255) // 256) * 256 if n_regs > 0 else 65536
    max_ctas_reg = min(32, 64 // nw, 65536 // max(1, regs_per_cta))
    warps_sm = max_ctas_reg * nw
    print(
        f"{label:42s} | w={nw} s={ns} | regs={n_regs:3d} stk={n_stk:3d} STL={stl:2d} LDL={ldl:2d} smem={smem_b:5d} | {max_ctas_reg:2d} CTA/SM ({warps_sm:2d}/64 w)"
    )
    return n_regs, stl + ldl


def main() -> None:
    bad = 0
    print("=== PART A: RES_FWD_VARIANTS (BF16 in, FP32 res, store_y=False) ===")
    for name, fcfg in PA.RES_FWD_VARIANTS.items():
        kind, rows_or_bn, bc, nw, ns = fcfg[:5]
        mr = int(fcfg[5]) if len(fcfg) > 5 else 0
        sig = {
            "X_ptr": "*bf16", "W_ptr": "*fp32",
            "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
            "SC_ptr": "*fp32", "R_ptr": "*fp32", "Y_ptr": "*bf16", "OUT_ptr": "*fp32",
            "stride_xn": "i32", "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
            "stride_rn": "i32", "stride_yn": "i32", "stride_on": "i32",
            "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
        }
        if kind == "u4":
            ce = {"EXACT_RN": True, "ROWS": rows_or_bn, "BLOCK_C": bc, "STORE_Y": False, "HAS_RES": True}
            _, sp = compile_spec(PA._sconv_res_fwd_u4_kernel, sig, ce, nw, ns, f"PA.fwd.{name}", mr=mr)
        else:
            ce = {"EXACT_RN": True, "BLOCK_N": rows_or_bn, "BLOCK_C": bc, "STORE_Y": False, "HAS_RES": True}
            _, sp = compile_spec(PA._sconv_res_fwd_kernel, sig, ce, nw, ns, f"PA.fwd.{name}", mr=mr)
        bad += int(sp > 0)

    print("\n=== PART A: RES4 BWD_VARIANTS (WRITE_DRES=True, BF16 go/x/dres) ===")
    for name, bcfg in PA.RES_BWD_VARIANTS.items():
        rows, bc, nw, ns = bcfg[:4]
        mr = int(bcfg[4]) if len(bcfg) > 4 else 0
        kern = PA._sconv_res3_bwd_u4_kernel if name.startswith("u4_") else PA._sconv_res3_bwd_scan_kernel
        sig = {
            "GO_ptr": "*bf16", "X_ptr": "*bf16", "W_ptr": "*fp32", "SC_ptr": "*fp32",
            "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
            "DX_ptr": "*bf16", "DW_PART_ptr": "*fp32", "DSC_PART_ptr": "*fp32", "DRES_ptr": "*bf16",
            "stride_gn": "i32", "stride_xn": "i32",
            "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
            "stride_dxn": "i32", "stride_dres": "i32",
            "N": "i32", "C": "i32", "scale": "fp32",
        }
        ce = {"ROWS": rows, "BLOCK_C": bc, "WRITE_DRES": True}
        _, sp = compile_spec(kern, sig, ce, nw, ns, f"PA.res4_bwd.{name}", mr=mr)
        bad += int(sp > 0)

    print("\n=== PART B: PAIRED KV FWD & BWD VARIANTS (HD=64 & HD=128) ===")
    for hd in (64, 128):
        for name, (rows, tile_n, nw, ns) in PB.FWD_VARIANTS.items():
            if nw * 32 > hd:
                continue
            sig = {
                "KX_ptr": "*bf16", "KDYN_ptr": "*bf16", "KSW_ptr": "*fp32", "KOUT_ptr": "*bf16",
                "VX_ptr": "*bf16", "VDYN_ptr": "*bf16", "VSW_ptr": "*fp32", "VOUT_ptr": "*bf16",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "stride_kxn": "i32", "stride_kdn": "i32", "stride_kon": "i32",
                "stride_vxn": "i32", "stride_vdn": "i32", "stride_von": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "N": "i32", "C": "i32", "inv_sqrt9": "fp32",
            }
            ce = {"ROWS": rows, "TILE_N": tile_n, "HD": hd}
            _, sp = compile_spec(PB._dyn_sconv_kv_fwd_scan_kernel, sig, ce, nw, ns, f"PB.kv_fwd.hd{hd}.{name}")
            bad += int(sp > 0)
        for name, cfg in PB.BWD_VARIANTS.items():
            kind, rows, tile_n, nw, ns, atomic_dsw, mr = PB._unpack_bwd_cfg(cfg)
            if nw * 32 > hd or (mr and nw * 32 != hd):
                continue
            sig = {
                "KGY_ptr": "*bf16", "KX_ptr": "*bf16", "KDYN_ptr": "*bf16", "KSW_ptr": "*fp32",
                "KDX_ptr": "*bf16", "KDDYN_ptr": "*bf16", "KDSW_ptr": "*fp32",
                "VGY_ptr": "*bf16", "VX_ptr": "*bf16", "VDYN_ptr": "*bf16", "VSW_ptr": "*fp32",
                "VDX_ptr": "*bf16", "VDDYN_ptr": "*bf16", "VDSW_ptr": "*fp32",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "stride_kgn": "i32", "stride_kxn": "i32", "stride_kdn": "i32", "stride_kdxn": "i32", "stride_kddn": "i32",
                "stride_vgn": "i32", "stride_vxn": "i32", "stride_vdn": "i32", "stride_vdxn": "i32", "stride_vddn": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "N": "i32", "C": "i32", "inv_sqrt9": "fp32",
            }
            js = bool(nw > 1)
            if kind == "pipe":
                ce = {"ROWS": rows, "HD": hd, "JOIN_SUM": js, "ATOMIC_DSW": atomic_dsw}
                _, sp = compile_spec(PB._dyn_sconv_kv_bwd_pipe_kernel, sig, ce, nw, ns, f"PB.kv_bwd.hd{hd}.{name}", mr=mr)
            else:
                ce = {"ROWS": rows, "TILE_N": tile_n, "HD": hd, "JOIN_SUM": js, "ATOMIC_DSW": atomic_dsw}
                _, sp = compile_spec(PB._dyn_sconv_kv_bwd_scan_kernel, sig, ce, nw, ns, f"PB.kv_bwd.hd{hd}.{name}", mr=mr)
            bad += int(sp > 0)
    print(f"\nSUMMARY: spilled_specs={bad}")
    assert bad == 0, f"Found {bad} spilled cubin specs!"


if __name__ == "__main__":
    main()
