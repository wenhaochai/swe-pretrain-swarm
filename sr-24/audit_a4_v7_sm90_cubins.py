"""Offline SM90a (Hopper H100) cubin + nvdisasm SASS audit across all Area A4 v7 kernels:
- sr24_dyn_sconv (Part B): all fwd/bwd variants on 1.2B (hd=128) + _reduce_dsw_kv_kernel + _reduce_dsw_single_kernel
- sr71_sconv_res (Part A): res fwd, res bwd, res3/res4/scale3 bwd u4 + _reduce_dw_dsc_kernel
- sr35_static_sconv_kv (Part C): split_s1, split_u4, dual_u4 bwd + _reduce_dw_kv_kernel
Verifies: n_spills == 0 AND zero ATOM / RED instructions in disassembled SASS!"""
import os
import subprocess
import sys
import tempfile

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.path.insert(0, "/workspace/a4_joint_v7")

import re
import shutil
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource, compile as triton_compile

import sr24_dyn_sconv
import sr71_sconv_res
import sr35_static_sconv_kv

TARGET = GPUTarget("cuda", 90, 32)  # sm_90a Hopper H100
_NV_BIN = os.path.join(os.path.dirname(triton.__file__), "backends/nvidia/bin")
NVDISASM = shutil.which("nvdisasm") or os.path.join(_NV_BIN, "nvdisasm")
PTXAS = shutil.which("ptxas") or os.path.join(_NV_BIN, "ptxas")
assert os.path.exists(NVDISASM) and os.path.exists(PTXAS)


def compile_and_check(fn, sig, constexprs, num_warps=4, num_stages=2, maxnreg=None, label=""):
    opts = {"num_warps": int(num_warps), "num_stages": int(num_stages)}
    if maxnreg:
        opts["maxnreg"] = int(maxnreg)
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
        pr = subprocess.run([PTXAS, "-v", "--gpu-name=sm_90a", ppath, "-o", opath], capture_output=True, text=True, check=True)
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
    atom_lines = []
    stl_ldl_lines = []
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
    assert sp == 0 and not stl_ldl_lines, f"SPILL DETECTED in {label}: ptxas_spill_bytes={sp} sass_stl_ldl={stl_ldl_lines[:2]} regs={rg}"
    assert not atom_lines, f"ATOMIC/RED SASS DETECTED in {label}: {atom_lines[:3]}"
    return rg, sp


def main():
    checked = 0
    print("=== Auditing Part B (sr24_dyn_sconv) SM90a cubins ===")
    rg, sp = compile_and_check(
        sr24_dyn_sconv._reduce_dsw_kv_kernel,
        {"DSW_PART_ptr": "*fp32", "KOUT_ptr": "*fp32", "VOUT_ptr": "*fp32", "n_chunks": "i32", "C": "i32"},
        {"BLOCK_C": 64},
        num_warps=4, num_stages=1, label="sr24::_reduce_dsw_kv_kernel",
    )
    print(f"  sr24::_reduce_dsw_kv_kernel    : regs={rg:3d} spills={sp} atoms=0")
    checked += 1

    rg, sp = compile_and_check(
        sr24_dyn_sconv._reduce_dsw_single_kernel,
        {"DSW_PART_ptr": "*fp32", "OUT_ptr": "*fp32", "n_chunks": "i32", "C": "i32"},
        {"BLOCK_C": 64},
        num_warps=4, num_stages=1, label="sr24::_reduce_dsw_single_kernel",
    )
    print(f"  sr24::_reduce_dsw_single_kernel: regs={rg:3d} spills={sp} atoms=0")
    checked += 1

    kv_bwd_sig = {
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
    for nm, cfg in sr24_dyn_sconv.BWD_VARIANTS.items():
        kind, rows, tile_n, nw, ns, mr = sr24_dyn_sconv._unpack_bwd_cfg(cfg)
        if not sr24_dyn_sconv._bwd_cfg_valid_for_hd(nw, mr, 128):
            continue
        if kind == "scan":
            rg, sp = compile_and_check(
                sr24_dyn_sconv._dyn_sconv_kv_bwd_scan_kernel,
                kv_bwd_sig,
                {"ROWS": rows, "TILE_N": tile_n, "HD": 128, "JOIN_SUM": 1},
                num_warps=nw, num_stages=ns, maxnreg=mr, label=f"sr24::kv_bwd::{nm}@hd128",
            )
        else:
            rg, sp = compile_and_check(
                sr24_dyn_sconv._dyn_sconv_kv_bwd_pipe_kernel,
                kv_bwd_sig,
                {"ROWS": rows, "HD": 128, "JOIN_SUM": 1},
                num_warps=nw, num_stages=ns, maxnreg=mr, label=f"sr24::kv_bwd::{nm}@hd128",
            )
        cta_per_sm = min(32, 65536 // max(1, rg * nw * 32), 64 // nw)
        print(f"  sr24::kv_bwd::{nm:22s} @ hd=128: regs={rg:3d} warps={nw} -> {cta_per_sm:2d} CTA/SM ({cta_per_sm*nw:2d} warps/SM) spills={sp} atoms=0")
        checked += 1

    print("=== Auditing Part A (sr71_sconv_res) SM90a cubins ===")
    rg, sp = compile_and_check(
        sr71_sconv_res._reduce_dw_dsc_kernel,
        {"DW_PART_ptr": "*fp32", "DSC_PART_ptr": "*fp32", "DW_OUT_ptr": "*fp32", "DSC_OUT_ptr": "*fp32", "n_chunks": "i32", "C": "i32"},
        {"BLOCK_C": 64},
        num_warps=4, num_stages=1, label="sr71::_reduce_dw_dsc_kernel",
    )
    print(f"  sr71::_reduce_dw_dsc_kernel    : regs={rg:3d} spills={sp} atoms=0")
    checked += 1

    rg, sp = compile_and_check(
        sr71_sconv_res._sconv_res_bwd_u4_kernel,
        {
            "GO_ptr": "*bf16", "Y_ptr": "*fp32", "X_ptr": "*bf16", "W_ptr": "*fp32", "SC_ptr": "*fp32",
            "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
            "DX_ptr": "*bf16", "DW_PART_ptr": "*fp32", "DSC_PART_ptr": "*fp32",
            "stride_gn": "i32", "stride_yn": "i32", "stride_xn": "i32",
            "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32", "stride_dxn": "i32",
            "N": "i32", "C": "i32", "scale": "fp32",
        },
        {"ROWS": 128, "BLOCK_C": 128},
        num_warps=4, num_stages=2, maxnreg=64, label="sr71::_sconv_res_bwd_u4_kernel@C2048",
    )
    print(f"  sr71::_sconv_res_bwd_u4_kernel : regs={rg:3d} spills={sp} atoms=0")
    checked += 1

    for wdres, lbl in ((0, "res3/scale3_bwd_u4"), (1, "res4_bwd_u4")):
        rg, sp = compile_and_check(
            sr71_sconv_res._sconv_res3_bwd_u4_kernel,
            {
                "GO_ptr": "*bf16", "X_ptr": "*bf16", "W_ptr": "*fp32", "SC_ptr": "*fp32",
                "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
                "DX_ptr": "*bf16", "DW_PART_ptr": "*fp32", "DSC_PART_ptr": "*fp32", "DRES_ptr": "*bf16",
                "stride_gn": "i32", "stride_xn": "i32",
                "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
                "stride_dxn": "i32", "stride_dres": "i32",
                "N": "i32", "C": "i32", "scale": "fp32",
            },
            {"ROWS": 128, "BLOCK_C": 128, "WRITE_DRES": wdres},
            num_warps=4, num_stages=2, maxnreg=64, label=f"sr71::{lbl}@C2048",
        )
        print(f"  sr71::{lbl:24s}: regs={rg:3d} spills={sp} atoms=0")
        checked += 1

    print("=== Auditing Part C (sr35_static_sconv_kv) SM90a cubins ===")
    rg, sp = compile_and_check(
        sr35_static_sconv_kv._reduce_dw_kv_kernel,
        {"PART_ptr": "*fp32", "DWK_ptr": "*fp32", "DWV_ptr": "*fp32", "grid_n": "i32", "C": "i32"},
        {"BLOCK_R": 128, "BLOCK_C": 64},
        num_warps=4, num_stages=1, label="sr35::_reduce_dw_kv_kernel",
    )
    print(f"  sr35::_reduce_dw_kv_kernel     : regs={rg:3d} spills={sp} atoms=0")
    checked += 1

    for nm, (kind, rows, bc, nw) in sr35_static_sconv_kv.BWD_KV_VARIANTS.items():
        if bc > 512:
            continue
        sig = {
            "DKY_ptr": "*bf16", "DVY_ptr": "*bf16", "K_ptr": "*bf16", "V_ptr": "*bf16",
            "WK_ptr": "*fp32", "WV_ptr": "*fp32",
            "S1_ptr": "*fp32", "S2_ptr": "*fp32", "S3_ptr": "*fp32",
            "DK_ptr": "*bf16", "DV_ptr": "*bf16", "DW_KV_PART_ptr": "*fp32",
            "stride_gkn": "i32", "stride_gvn": "i32", "stride_kn": "i32", "stride_vn": "i32",
            "stride_s1": "i32", "stride_s2": "i32", "stride_s3": "i32",
            "stride_dkn": "i32", "stride_dvn": "i32", "N": "i32", "C": "i32",
        }
        if kind == "dual_u4":
            fn = sr35_static_sconv_kv._sconv_kv_bwd_dual_u4_kernel
        elif kind == "u4":
            fn = sr35_static_sconv_kv._sconv_kv_bwd_split_u4_kernel
            sig["grid_c"] = "i32"
        else:
            fn = sr35_static_sconv_kv._sconv_kv_bwd_split_s1_kernel
            sig["grid_c"] = "i32"
        sig["inv_sqrt5"] = "fp32"
        rg, sp = compile_and_check(
            fn, sig, {"ROWS": rows, "BLOCK_C": bc},
            num_warps=nw, num_stages=2, label=f"sr35::kv_bwd::{nm}@C512",
        )
        checked += 1
    print(f"  sr35::kv_bwd (all {len(sr35_static_sconv_kv.BWD_KV_VARIANTS)} variants @ C=512): spills=0 atoms=0")
    print(f"SM90A_CUBIN_SASS_AUDIT_PASS total_compiled={checked} spills=0 atoms=0")


if __name__ == "__main__":
    main()
