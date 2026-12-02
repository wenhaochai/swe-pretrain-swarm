"""Offline Hopper SM90 (`sm_90`) cubin compilation and register/spill gate for `inkling_softcap_ce`."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime.jit import MockTensor, mangle_type

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import inkling_softcap_ce as C  # noqa: E402

CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
TARGET = GPUTarget("cuda", 90, 32)


def build_sig(fn, args, const):
    sig = {}
    for name, a in zip(fn.arg_names, args):
        if name in const:
            sig[name] = "constexpr"
        elif isinstance(a, torch.dtype):
            sig[name] = mangle_type(MockTensor(a))
        else:
            sig[name] = mangle_type(a)
    return sig


def inspect_cubin(fn, args, const, nw: int, ns: int) -> dict:
    src = ASTSource(fn, build_sig(fn, args, const), constexprs=const)
    k = triton.compile(src, target=TARGET, options={"num_warps": nw, "num_stages": ns})
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([CUOBJDUMP, "-res-usage", f.name], capture_output=True, text=True, check=True).stdout
    m_reg = re.search(r"REG:(\d+)\s+STACK:(\d+)", out)
    assert m_reg is not None, f"Failed to parse cuobjdump:\n{out}"
    m_loc = re.search(r"LOCAL:(\d+)", out)
    regs, stack = int(m_reg.group(1)), int(m_reg.group(2))
    local = int(m_loc.group(1)) if m_loc else 0
    spills = getattr(k, "n_spills", 0) or 0
    return dict(regs=regs, stack=stack, local=local, spills=spills, shared=int(k.metadata.shared))


def main():
    rows = []
    ok = True
    mode_names = {0: "linear", 1: "tanh  ", 2: "asym23"}

    # 1. Primary fused 1-kernel in-place CE (`_softcap_inplace_ce_kernel`)
    for mode in (0, 1, 2):
        for has_bias in (False, True):
            for has_zloss in (False, True):
                for out_dt in (torch.bfloat16, torch.float32):
                    bias_dts = (torch.float32, torch.bfloat16) if has_bias else (out_dt,)
                    for bias_dt in bias_dts:
                        for cfg_tag, (bv, nw, ns) in (("SMALL_256 ", C.SMALL_CFG), ("LARGE_4096", C.LARGE_CFG)):
                            if cfg_tag == "SMALL_256 " and (has_zloss or bias_dt == torch.bfloat16):
                                continue
                            v = 512 if bv == 256 else 128256
                            nt = triton.cdiv(v, bv)
                            const = dict(MODE=mode, HAS_BIAS=has_bias, HAS_ZLOSS=has_zloss, BLOCK_V=bv, N_TILES=nt)
                            args = (
                                out_dt, bias_dt, torch.int64, torch.float32, torch.float32, torch.float32,
                                v, (1 if has_bias else 0), 1, 1,
                                v,
                                23.0, 5.0, 1.0 / 7.5, 23.0 / 7.5, 1.0, 1e-4,
                                mode, has_bias, has_zloss, bv, nt,
                            )
                            r = inspect_cubin(C._softcap_inplace_ce_kernel, args, const, nw, ns)
                            rec = dict(
                                kernel="inplace_ce", mode=mode_names[mode].strip(), has_bias=has_bias,
                                has_zloss=has_zloss, out_dt=str(out_dt)[6:], bias_dt=str(bias_dt)[6:],
                                cfg=cfg_tag.strip(), **r,
                            )
                            rows.append(rec)
                            print(
                                f"[inplace] mode={mode_names[mode]} bias={int(has_bias)}({str(bias_dt)[6:]:8s}) "
                                f"z={int(has_zloss)} out={str(out_dt)[6:]:8s} {cfg_tag} | "
                                f"REG:{r['regs']:3d} STACK:{r['stack']} LOCAL:{r['local']} smem:{r['shared']:4d}",
                                flush=True,
                            )
                            ok &= (r["stack"] == 0 and r["local"] == 0 and r["spills"] == 0)

    # 2. Deterministic `dbias` companion kernels (`_softcap_ce_fwd_lse_kernel`, `_softcap_ce_dbias_part_kernel`, `_softcap_ce_bwd_inplace_kernel`)
    bv, nw, ns = C.DBIAS_ROW_CFG
    bv_db, gm_db, nw_db, ns_db = C.DBIAS_CFG
    v = 128256
    nt = triton.cdiv(v, bv)
    for mode in (0, 1, 2):
        for has_zloss in (False, True):
            c_lse = dict(MODE=mode, HAS_BIAS=True, HAS_ZLOSS=has_zloss, BLOCK_V=bv, N_TILES=nt)
            a_lse = (
                torch.bfloat16, torch.float32, torch.int64, torch.float32, torch.float32, torch.float32,
                v, 1, 1, 1, v, 23.0, 5.0, 1.0 / 7.5, 1.0, 1e-4,
                mode, True, has_zloss, bv, nt,
            )
            r1 = inspect_cubin(C._softcap_ce_fwd_lse_kernel, a_lse, c_lse, nw, ns)

            c_db = dict(MODE=mode, HAS_BIAS=True, HAS_ZLOSS=has_zloss, BLOCK_V=bv_db, GROUP_M=gm_db)
            a_db = (
                torch.bfloat16, torch.float32, torch.int64, torch.float32, torch.float32, torch.float32, torch.float32,
                v, 1, 1, 1, v, 4096, v, 23.0, 5.0, 1.0 / 7.5, 1.0, 1e-4,
                mode, True, has_zloss, bv_db, gm_db,
            )
            r2 = inspect_cubin(C._softcap_ce_dbias_part_kernel, a_db, c_db, nw_db, ns_db)

            c_bw = dict(MODE=mode, HAS_BIAS=True, HAS_ZLOSS=has_zloss, BLOCK_V=bv, N_TILES=nt)
            a_bw = (
                torch.bfloat16, torch.float32, torch.int64, torch.float32, torch.float32, torch.float32,
                v, 1, 1, 1, v, 23.0, 5.0, 1.0 / 7.5, 23.0 / 7.5, 1.0, 1e-4,
                mode, True, has_zloss, bv, nt,
            )
            r3 = inspect_cubin(C._softcap_ce_bwd_inplace_kernel, a_bw, c_bw, nw, ns)

            for kname, r in (("fwd_lse", r1), ("dbias_part", r2), ("bwd_inplace", r3)):
                rows.append(dict(kernel=kname, mode=mode_names[mode].strip(), has_bias=True, has_zloss=has_zloss, **r))
                print(
                    f"[{kname:11s}] mode={mode_names[mode]} z={int(has_zloss)} | "
                    f"REG:{r['regs']:3d} STACK:{r['stack']} LOCAL:{r['local']} smem:{r['shared']:4d}",
                    flush=True,
                )
                ok &= (r["stack"] == 0 and r["local"] == 0 and r["spills"] == 0)

    max_reg = max(r["regs"] for r in rows)
    max_smem = max(r["shared"] for r in rows)
    report_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sm90_cubin_report.json")
    with open(report_path, "w") as f:
        json.dump(dict(total_specializations=len(rows), max_regs=max_reg, max_smem=max_smem, all_zero_spill=ok, rows=rows), f, indent=2)
    print(f"SM90 OFFLINE COMPILE ({len(rows)}/{len(rows)} specs, max_reg={max_reg}, max_smem={max_smem} B):",
          "ALL ZERO-SPILL PASS" if ok else "SPILL DETECTED", flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
