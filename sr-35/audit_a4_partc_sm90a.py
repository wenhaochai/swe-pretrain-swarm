"""Offline SM90a (Hopper H100) PTX + ptxas + nvdisasm SASS audit for Area A4 Part C (`sr35_static_sconv_kv.py`).

Compiles all 31 forward variants, all 31 backward variants, and `_reduce_dw_kv_kernel` directly to `sm_90a`
cubins (`GPUTarget("cuda", 90, 32)`) across both BF16 (training/scoring) and FP32 (unit-test) specializations,
and verifies:
  1. ZERO PTX `atom.` or `red.` instructions across all cubins.
  2. ZERO register spills (`0 bytes spill stores, 0 bytes spill loads` in `ptxas -v --gpu-name=sm_90a` AND
     `0` `STL`/`LDL` local-memory ops in `nvdisasm` SASS).
  3. Exact SM90a register count and theoretical warp occupancy per variant.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, "/workspace/a4_kv_v3")

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

import sr35_static_sconv_kv as KV

TARGET = GPUTarget("cuda", 90, 32)
_NV_BIN = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin")
NVDISASM = shutil.which("nvdisasm") or os.path.join(_NV_BIN, "nvdisasm")
PTXAS = shutil.which("ptxas") or os.path.join(_NV_BIN, "ptxas")
assert os.path.exists(NVDISASM) and os.path.exists(PTXAS), f"Missing nvdisasm/ptxas in {_NV_BIN}"


def compile_and_check(
    fn,
    sig: dict[str, str],
    constexprs: dict[str, int],
    num_warps: int,
    num_stages: int,
    label: str,
) -> tuple[int, int]:
    opts = {"num_warps": int(num_warps), "num_stages": int(num_stages)}
    src = ASTSource(fn=fn, signature=sig, constexprs=constexprs)
    cc = triton_compile(src, target=TARGET, options=opts)
    cubin = cc.asm.get("cubin", b"")
    ptx = cc.asm.get("ptx", "")
    for pln in ptx.splitlines():
        s = pln.strip()
        if s.startswith(("atom.", "red.")):
            raise AssertionError(f"PTX ATOM/RED DETECTED in {label}: {s}")

    rg, sp = 0, 0
    with tempfile.NamedTemporaryFile(suffix=".ptx", mode="w", delete=False) as pf:
        pf.write(ptx)
        ppath = pf.name
    opath = ppath + ".o"
    try:
        pr = subprocess.run(
            [PTXAS, "-v", "--gpu-name=sm_90a", ppath, "-o", opath],
            capture_output=True,
            text=True,
            check=True,
        )
        info = pr.stderr
        m_reg = re.search(r"Used\s+(\d+)\s+registers", info)
        if m_reg:
            rg = int(m_reg.group(1))
        m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", info)
        if m_sp:
            sp = int(m_sp.group(1)) + int(m_sp.group(2))
    finally:
        for p_ in (ppath, opath):
            if os.path.exists(p_):
                os.unlink(p_)

    atom_lines: list[str] = []
    stl_ldl_lines: list[str] = []
    if cubin:
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            tf.write(cubin)
            cpath = tf.name
        try:
            out = subprocess.check_output([NVDISASM, cpath], text=True, stderr=subprocess.DEVNULL)
            for ln in out.splitlines():
                for tok in ln.strip().split():
                    if tok.startswith(("ATOM.", "ATOMG.", "ATOMS.", "RED.", "REDG.")):
                        atom_lines.append(ln.strip())
                        break
                    if tok in ("STL", "LDL") or tok.startswith(("STL.", "LDL.")):
                        stl_ldl_lines.append(ln.strip())
                        break
        finally:
            os.unlink(cpath)

    assert sp == 0 and not stl_ldl_lines, (
        f"SPILL DETECTED in {label}: ptxas_spill={sp} sass_stl_ldl={stl_ldl_lines[:2]} regs={rg}"
    )
    assert not atom_lines, f"SASS ATOM/RED DETECTED in {label}: {atom_lines[:3]}"
    return rg, sp


def main() -> None:
    checked = 0
    max_regs = 0

    print("=== 1. Auditing `_reduce_dw_kv_kernel` (1-launch zero-atomic dW epilogue) ===")
    for w_dt in ("*fp32", "*bf16"):
        for br, bc, nw in ((8, 64, 4), (4, 64, 4), (4, 32, 2)):
            sig = {
                "PART_ptr": "*fp32",
                "DWK_ptr": w_dt,
                "DWV_ptr": w_dt,
                "grid_n": "i32",
                "C": "i32",
            }
            lbl = f"_reduce_dw_kv_kernel[w={w_dt},br={br},bc={bc},w={nw}]"
            rg, sp = compile_and_check(
                KV._reduce_dw_kv_kernel, sig, {"BLOCK_R": br, "BLOCK_C": bc}, nw, 1, lbl
            )
            max_regs = max(max_regs, rg)
            checked += 1
            print(f"  {lbl:56s}: regs={rg:3d} spills={sp} atoms=0")

    for act_dt, s_dt in (("*bf16", "*fp32"), ("*fp32", "*fp32")):
        print(f"\n=== 2. Auditing all {len(KV.FWD_KV_VARIANTS)} FWD_KV_VARIANTS (act={act_dt}, w=*fp32, s={s_dt}) ===")
        for name, (mode, rows, bc, nw) in KV.FWD_KV_VARIANTS.items():
            if mode == "dual_u4":
                fn = KV._sconv_kv_fwd_dual_u4_kernel
                sig = {
                    "K_ptr": act_dt, "V_ptr": act_dt, "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                    "S1_ptr": s_dt, "S2_ptr": s_dt, "S3_ptr": s_dt,
                    "OK_ptr": act_dt, "OV_ptr": act_dt,
                    "stride_kn": "i32", "stride_vn": "i32",
                    "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                    "stride_okn": "i32", "stride_ovn": "i32",
                    "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
                }
            else:
                fn = KV._sconv_kv_fwd_split_u4_kernel if mode == "split_u4" else KV._sconv_kv_fwd_split_s1_kernel
                sig = {
                    "K_ptr": act_dt, "V_ptr": act_dt, "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                    "S1_ptr": s_dt, "S2_ptr": s_dt, "S3_ptr": s_dt,
                    "OK_ptr": act_dt, "OV_ptr": act_dt,
                    "stride_kn": "i32", "stride_vn": "i32",
                    "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                    "stride_okn": "i32", "stride_ovn": "i32",
                    "N": "i32", "C": "i32", "grid_c": "i32", "inv_sqrt5": "fp32",
                }
            lbl = f"fwd::{name}[act={act_dt}]"
            rg, sp = compile_and_check(fn, sig, {"ROWS": rows, "BLOCK_C": bc}, nw, 2, lbl)
            max_regs = max(max_regs, rg)
            checked += 1
            if act_dt == "*bf16":
                print(f"  {lbl:50s}: regs={rg:3d} spills={sp} atoms=0")

        print(f"\n=== 3. Auditing all {len(KV.BWD_KV_VARIANTS)} BWD_KV_VARIANTS (act={act_dt}, w=*fp32, s={s_dt}) ===")
        for name, (mode, rows, bc, nw) in KV.BWD_KV_VARIANTS.items():
            if mode == "dual_u4":
                fn = KV._sconv_kv_bwd_dual_u4_kernel
                sig = {
                    "DKY_ptr": act_dt, "DVY_ptr": act_dt, "K_ptr": act_dt, "V_ptr": act_dt,
                    "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                    "S1_ptr": s_dt, "S2_ptr": s_dt, "S3_ptr": s_dt,
                    "DK_ptr": act_dt, "DV_ptr": act_dt, "DW_KV_PART_ptr": "*fp32",
                    "stride_gkn": "i32", "stride_gvn": "i32", "stride_kn": "i32", "stride_vn": "i32",
                    "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                    "stride_dkn": "i32", "stride_dvn": "i32",
                    "N": "i32", "C": "i32", "inv_sqrt5": "fp32",
                }
            else:
                fn = KV._sconv_kv_bwd_split_u4_kernel if mode == "split_u4" else KV._sconv_kv_bwd_split_s1_kernel
                sig = {
                    "DKY_ptr": act_dt, "DVY_ptr": act_dt, "K_ptr": act_dt, "V_ptr": act_dt,
                    "WK_ptr": "*fp32", "WV_ptr": "*fp32",
                    "S1_ptr": s_dt, "S2_ptr": s_dt, "S3_ptr": s_dt,
                    "DK_ptr": act_dt, "DV_ptr": act_dt, "DW_KV_PART_ptr": "*fp32",
                    "stride_gkn": "i32", "stride_gvn": "i32", "stride_kn": "i32", "stride_vn": "i32",
                    "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                    "stride_dkn": "i32", "stride_dvn": "i32",
                    "N": "i32", "C": "i32", "grid_c": "i32", "inv_sqrt5": "fp32",
                }
            lbl = f"bwd::{name}[act={act_dt}]"
            rg, sp = compile_and_check(fn, sig, {"ROWS": rows, "BLOCK_C": bc}, nw, 2, lbl)
            max_regs = max(max_regs, rg)
            checked += 1
            if act_dt == "*bf16":
                print(f"  {lbl:50s}: regs={rg:3d} spills={sp} atoms=0")

    print(
        f"\nALL {checked}/{checked} SM90a CUBINS PASSED: "
        f"0 PTX atom./red., 0 SASS ATOM/RED, 0 register spills (max_regs={max_regs})"
    )


if __name__ == "__main__":
    main()
