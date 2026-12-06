#!/usr/bin/env python3
"""Offline Hopper `sm_90a` PTX, `ptxas --gpu-name=sm_90a -v`, & `cuobjdump --dump-sass` audit
for `sr53_attn_dq128_det.py` (`_bwd_dq_kernel_w10_pw3_det` + `_reduce_dps_and_zero_kernel`).

Intercepts the exact production Python launcher (`launch_dq_sr53_w10_pw3_det`) across `1.2B`
(`H=16, KV=4, GQA=4, hd=128`, `is_sliding=True/False`) and secondary `hd=128` GQA shapes
(`GQA in {8, 2}`), compiles every `@gluon.jit` and `@triton.jit` specialization to actual
Hopper `sm_90a` PTX and cubin via `triton.compile(..., target=GPUTarget("cuda", 90, 64))` +
`ptxas --gpu-name=sm_90a -lineinfo -v` + `cuobjdump --dump-sass`, and verifies:
  1. `0` PTX `atom.*` / `red.*` and `0` SASS `ATOM*` / `RED*` machine instructions across 100%
     of `sr53_attn_dq128_det` kernels.
  2. `0 / 0` spill stores / spill loads and `<= 116,224 B` (`113.50 KiB`) SMEM (`2 CTAs/SM`,
     `8 warps/SM`) across all `_bwd_dq_kernel_w10_pw3_det` specializations.
  3. Explicit visible `ValueError` on unsupported `GQA == 1` (`0` silent fallback).
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

HERE = os.path.dirname(os.path.abspath(__file__))
DET_DIR = os.path.join(HERE, "a2-w10-live60-det")
if os.path.isdir(DET_DIR) and DET_DIR not in sys.path:
    sys.path.insert(0, DET_DIR)

import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.runtime.driver import driver as triton_driver
from triton.runtime.jit import KernelInterface

import sr53_attn_dq128_det as DQ_DET

TARGET_SM90A = GPUTarget("cuda", 90, 64)
PTXAS_BIN = get_ptxas(90).path
CUOBJDUMP_BIN = os.path.join(os.path.dirname(PTXAS_BIN), "cuobjdump")


class _OfflineSm90aDriver:
    def get_current_target(self):
        return TARGET_SM90A


triton_driver.set_active(_OfflineSm90aDriver())

ATOM_LINE_RE = re.compile(r"^\s*(?:@\S+\s+)?(?:atom|red)\.[^\n]+", re.MULTILINE)
SASS_ATOM_RE = re.compile(r"/\*[0-9a-f]+\*/\s*(?:@\S+\s+)?(?:ATOM[GS]?|RED[GS]?)\b[^\n]+")
SASS_SPILL_RE = re.compile(r"/\*[0-9a-f]+\*/\s*(?:@\S+\s+)?(?:STL|LDL)\b[^\n]+")
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
REG_RE = re.compile(r"Used\s+(\d+)\s+registers")


def _bind_call(fn, args: tuple, kwargs: dict):
    kw = dict(kwargs)
    kw["debug"] = False
    _, _, target, backend, binder = fn.create_binder()
    bound_args, specialization, options = binder(*args, **kw)
    options_obj, signature, constexprs, attrs = fn._pack_args(
        backend, kw, bound_args, specialization, options
    )
    opt_dict = {
        k: v
        for k, v in options_obj.__dict__.items()
        if k in ("num_warps", "num_stages", "num_ctas", "maxnreg") and v is not None
    }
    return target, signature, constexprs, attrs, opt_dict


def _compile_captured_call(label: str, fn, args: tuple, kwargs: dict) -> dict:
    target, sig, constexprs, attrs, opt = _bind_call(fn, args, kwargs)
    is_gluon = getattr(fn, "is_gluon", lambda: False)()
    src = fn.ASTSource(fn=fn, signature=sig, constexprs=constexprs, attrs=attrs)
    cc = triton.compile(src, target=target, options=opt)
    ptx = cc.asm["ptx"]
    atom_lines = [ln.strip() for ln in ATOM_LINE_RE.findall(ptx)]

    with tempfile.TemporaryDirectory(dir="/tmp") as td:
        ptx_path = os.path.join(td, "k.ptx")
        cubin_path = os.path.join(td, "k.cubin")
        with open(ptx_path, "w", encoding="utf-8") as f:
            f.write(ptx)
        proc = subprocess.run(
            [PTXAS_BIN, "-lineinfo", "-v", "--gpu-name=sm_90a", ptx_path, "-o", cubin_path],
            capture_output=True,
            text=True,
            check=True,
        )
        info = proc.stderr + "\n" + proc.stdout
        sass_proc = subprocess.run(
            [CUOBJDUMP_BIN, "--dump-sass", cubin_path],
            capture_output=True,
            text=True,
            check=True,
        )
        sass_atoms = [ln.strip() for ln in SASS_ATOM_RE.findall(sass_proc.stdout)]
        sass_spills = [ln.strip() for ln in SASS_SPILL_RE.findall(sass_proc.stdout)]

    m_spill = SPILL_RE.search(info)
    spill_stores = int(m_spill.group(1)) if m_spill else 0
    spill_loads = int(m_spill.group(2)) if m_spill else 0
    regs_all = [int(x) for x in REG_RE.findall(info)]
    regs = max(regs_all) if regs_all else -1
    smem_bytes = int(cc.metadata.shared)

    return {
        "label": label,
        "kernel": fn.__name__,
        "lang": "gluon" if is_gluon else "triton",
        "num_warps": opt.get("num_warps", 4),
        "smem_bytes": smem_bytes,
        "smem_kib": round(float(smem_bytes) / 1024.0, 2),
        "two_ctas_per_sm": bool(smem_bytes <= 116224),
        "regs": regs,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "sass_spill_insns": len(sass_spills),
        "ptx_atom_count": len(atom_lines),
        "sass_atom_count": len(sass_atoms),
    }


def main() -> None:
    # 1. Verify import purity & explicit ValueError on GQA == 1
    N, HD, DR, REL = 4096, 128, 16, 1024
    ds = torch.zeros((N,), dtype=torch.int32)
    de = torch.full((N,), N, dtype=torch.int32)
    P = torch.zeros((REL, DR), dtype=torch.float32)

    q1 = torch.zeros((N, 8, HD), dtype=torch.bfloat16)
    k1 = torch.zeros((N, 8, HD), dtype=torch.bfloat16)
    r1 = torch.zeros((N, 8, DR), dtype=torch.bfloat16)
    lse1 = torch.zeros((N, 8), dtype=torch.float32)
    gqa1_raised = False
    try:
        DQ_DET.launch_dq_sr53_w10_pw3_det(q1, q1, k1, k1, r1, P, lse1, lse1, ds, de, True, 1024, REL)
    except ValueError as exc:
        gqa1_raised = ("even GQA" in str(exc))
    assert gqa1_raised, "Expected visible ValueError on GQA == 1"

    captured: list[tuple[str, object, tuple, dict]] = []
    seen_keys: set[tuple] = set()
    cur_tag = [""]

    orig_getitem = KernelInterface.__getitem__

    def _hook_getitem(self, grid):
        def _runner(*args, **kwargs):
            _, sig, constexprs, attrs, opt = _bind_call(self, args, kwargs)
            key = (
                self.__name__,
                repr(sorted(sig.items())),
                repr(sorted(constexprs.items())),
                repr(sorted(attrs.items())),
                repr(sorted(opt.items())),
            )
            if key not in seen_keys:
                seen_keys.add(key)
                captured.append((cur_tag[0], self, args, kwargs))
        return _runner

    KernelInterface.__getitem__ = _hook_getitem
    try:
        dq_cases = [
            ("1.2B_dq_gqa4_sl1", 16, 4, True, 1024),
            ("1.2B_dq_gqa4_sl0", 16, 4, False, 32768),
            ("sec_dq_gqa8_sl1", 16, 2, True, 1024),
            ("sec_dq_gqa8_sl0", 16, 2, False, 32768),
            ("sec_dq_gqa2_sl1", 16, 8, True, 1024),
            ("sec_dq_gqa2_sl0", 16, 8, False, 32768),
        ]
        for tag, H, KV, sl, win in dq_cases:
            cur_tag[0] = tag
            q = torch.zeros((N, H, HD), dtype=torch.bfloat16)
            k = torch.zeros((N, KV, HD), dtype=torch.bfloat16)
            r = torch.zeros((N, H, DR), dtype=torch.bfloat16)
            lse = torch.zeros((N, H), dtype=torch.float32)
            DQ_DET.launch_dq_sr53_w10_pw3_det(q, q, k, k, r, P, lse, lse, ds, de, sl, win, REL)
    finally:
        KernelInterface.__getitem__ = orig_getitem

    rows = [_compile_captured_call(lbl, fn, a, kw) for lbl, fn, a, kw in captured]
    print("=== Offline Hopper sm_90a PTX + ptxas -v + cuobjdump --dump-sass Audit (sr53_attn_dq128_det.py) ===")
    for row in rows:
        print(json.dumps(row))
        assert row["ptx_atom_count"] == 0, f"PTX atomic found in {row}"
        assert row["sass_atom_count"] == 0, f"SASS atomic found in {row}"
        assert row["spill_stores"] == 0 and row["spill_loads"] == 0, f"Register spill in {row}"
        assert row["sass_spill_insns"] == 0, f"SASS STL/LDL found in {row}"
        if row["kernel"] == "_bwd_dq_kernel_w10_pw3_det":
            assert row["two_ctas_per_sm"], f"SMEM exceeds 2 CTAs/SM cap in {row}"
    print(f"ALL {len(rows)}/{len(rows)} sm_90a CUBINS PASSED: 0 PTX atomics, 0 SASS atomics, 0/0 spills, 2 CTAs/SM, GQA=1 ValueError OK")


if __name__ == "__main__":
    main()
