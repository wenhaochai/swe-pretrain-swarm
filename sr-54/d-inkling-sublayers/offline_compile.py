"""Offline Hopper SM90 (`sm_90`) cubin compilation and zero-spill gate for `inkling_sublayers`."""
from __future__ import annotations

import hashlib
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
import inkling_sublayers as S  # noqa: E402

CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
res_cache = {}
TARGET = GPUTarget("cuda", 90, 32)


def build_sig(fn, args, const):
    assert len(fn.arg_names) == len(args), f"{fn.__name__}: expected {len(fn.arg_names)} args, got {len(args)}"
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
    ptx_hash = hashlib.sha256(k.asm['ptx'].encode()).digest()
    if ptx_hash in res_cache:
        return res_cache[ptx_hash]
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(k.asm["cubin"])
        f.flush()
        out = subprocess.run([CUOBJDUMP, "-res-usage", f.name], capture_output=True, text=True, check=True).stdout
    m_reg = re.search(r"REG:(\d+)\s+STACK:(\d+)", out)
    assert m_reg is not None, f"Failed to parse cuobjdump:\n{out}"
    m_loc = re.search(r"LOCAL:(\d+)", out)
    regs, stack = int(m_reg.group(1)), int(m_reg.group(2))
    assert m_loc is not None, f"Missing LOCAL in cuobjdump:\n{out}"
    local = int(m_loc.group(1))
    # Offline CompiledKernel has no driver-populated spill count. Read the
    # assembler's byte counts instead; a missing diagnostic is not a zero.
    from triton.backends.nvidia.compiler import get_ptxas, sm_arch_from_capability
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'kernel.ptx')
        with open(path, 'w') as f:
            f.write(k.asm['ptx'])
        log = subprocess.run([get_ptxas(90).path, '-lineinfo', '-v',
                              '--gpu-name=' + sm_arch_from_capability(90), path,
                              '-o', os.path.join(tmp, 'kernel.cubin')],
                             check=True, capture_output=True, text=True).stderr
    m = re.search(r'(\d+) bytes spill stores,\s*(\d+) bytes spill loads', log)
    assert m is not None, f'Missing spill counts: {log}'
    res_cache[ptx_hash] = dict(regs=regs, stack=stack, local=local, spills=sum(map(int, m.groups())), shared=int(k.metadata.shared))
    return res_cache[ptx_hash]


def main():
    rows = []
    ok = True
    bf16, fp32 = torch.bfloat16, torch.float32
    N = 65536

    def rec_check(tag: str, fn, args, const, nw: int, ns: int):
        nonlocal ok
        r = inspect_cubin(fn, args, const, nw, ns)
        rows.append(dict(tag=tag, **r))
        print(
            f"{tag:52s} | REG:{r['regs']:3d} STACK:{r['stack']} LOCAL:{r['local']} "
            f"spills:{r['spills']} smem:{r['shared']:5d}",
            flush=True,
        )
        ok &= (r["stack"] == 0 and r["local"] == 0 and r["spills"] == 0)

    # 1. RMSNorm f32 -> bf16 fwd & bwd across D in {64, 512, 768, 1024, 1280}
    for D in (64, 512, 768, 1024, 1280):
        bd = max(16, triton.next_power_of_2(D))
        nw = 4 if bd <= 512 else 8
        for in_dt in (fp32, bf16):
            rec_check(
                f"rms_norm_fwd D={D} bd={bd} in={str(in_dt)[6:]}",
                S._rms_norm_bf16_fwd_kernel,
                (in_dt, fp32, bf16, fp32, D, D, N, D, 1.0 / D, 1e-6, bd),
                dict(BLOCK_D=bd), nw, 1,
            )
            rec_check(
                f"rms_norm_bwd D={D} bd={bd} in={str(in_dt)[6:]}",
                S._rms_norm_bf16_bwd_kernel,
                (bf16, in_dt, fp32, fp32, in_dt, fp32, D, D, D, N, D, 1.0 / D, 256, bd),
                dict(BLOCK_D=bd), nw, 1,
            )

    # 2. Softcapped SwiGLU fwd & in-place bwd (I in {192, 672, 1536, 3072, 3840} share same cubin)
    bn, bi, nw, ns = S.SWIGLU_CFG
    rec_check(
        f"softcap_swiglu_fwd ({bn}x{bi},w={nw},s={ns})",
        S._softcap_swiglu_fwd_kernel,
        (bf16, bf16, 6144, 3072, N, 3072, 4.0, 0.25, 25.0, 0.04, bn, bi),
        dict(BLOCK_N=bn, BLOCK_I=bi), nw, ns,
    )
    for wa in (True, False):
        rec_check(
            f"softcap_swiglu_bwd write_act={int(wa)} ({bn}x{bi},w={nw},s={ns})",
            S._softcap_swiglu_bwd_inplace_kernel,
            (bf16, bf16, 3072, 6144, N, 3072, 4.0, 0.25, 25.0, 0.04, wa, bn, bi),
            dict(WRITE_ACT=wa, BLOCK_N=bn, BLOCK_I=bi), nw, ns,
        )

    # 3. Sigmoid-mul fwd & in-place bwd
    bn, bd, nw, ns = S.SIGMUL_CFG
    rec_check(
        f"sigmoid_mul_fwd ({bn}x{bd},w={nw},s={ns})",
        S._sigmoid_mul_fwd_kernel,
        (bf16, bf16, bf16, 1024, 1024, 1024, N, 1024, bn, bd),
        dict(BLOCK_N=bn, BLOCK_D=bd), nw, ns,
    )
    for wg in (True, False):
        rec_check(
            f"sigmoid_mul_bwd write_gated={int(wg)} ({bn}x{bd},w={nw},s={ns})",
            S._sigmoid_mul_bwd_inplace_kernel,
            (bf16, bf16, bf16, bf16, 1024, 1024, 1024, 1024, N, 1024, wg, bn, bd),
            dict(WRITE_GATED=wg, BLOCK_N=bn, BLOCK_D=bd), nw, ns,
        )

    # 4. Post-sublayer static_sconv -> fp32 fwd & bwd
    bn, bc, nw, ns = S.SCONV_CFG
    rec_check(
        f"static_sconv_to_f32_fwd ({bn}x{bc},w={nw},s={ns})",
        S._static_sconv_to_f32_fwd_kernel,
        (bf16, fp32, fp32, fp32, fp32, fp32, 1024, 1, 1, 1, 1024, N, 1024, S._INV_SQRT5, bn, bc),
        dict(BLOCK_N=bn, BLOCK_C=bc), nw, ns,
    )
    rec_check(
        f"static_sconv_from_f32_bwd ({bn}x{bc},t={S.SCONV_BWD_TILES},w={nw},s={ns})",
        S._static_sconv_from_f32_bwd_kernel,
        (fp32, bf16, fp32, fp32, fp32, fp32, bf16, fp32, 1024, 1024, 1, 1, 1, 1024, N, 1024, S._INV_SQRT5, bn, bc, S.SCONV_BWD_TILES),
        dict(BLOCK_N=bn, BLOCK_C=bc, TILES=S.SCONV_BWD_TILES), nw, ns,
    )

    # 5. Headwise (Q, rel_states, sinks) clip fwd & bwd
    for hd, dr in ((32, 8), (64, 16)):
        for has_ls in (False, True):
            rec_check(
                f"qrel_sink_clip_fwd hd={hd} dr={dr} ls={int(has_ls)}",
                S._qrel_sink_clip_fwd_kernel,
                (
                    bf16, fp32, fp32, fp32,
                    bf16, bf16, fp32,
                    1808, 0, 1536, 1792,
                    16 * hd, hd,
                    16 * dr, dr,
                    16,
                    N, 16, 16.0, 8.0,
                    has_ls, hd, dr, S.QREL_BLOCK_N,
                ),
                dict(HAS_LOG_SCALE=has_ls, HD=hd, D_REL=dr, BLOCK_N=S.QREL_BLOCK_N), 4, 1,
            )
            rec_check(
                f"qrel_sink_clip_bwd hd={hd} dr={dr} ls={int(has_ls)}",
                S._qrel_sink_clip_bwd_kernel,
                (
                    bf16, bf16, bf16, fp32,
                    bf16, fp32, fp32,
                    fp32, fp32, fp32,
                    1808, 1808, 0, 1536, 1792,
                    16 * hd, hd,
                    16 * dr, dr,
                    16,
                    N, 16, 16.0, 8.0, 128,
                    has_ls, hd, dr, S.QREL_BLOCK_N,
                ),
                dict(HAS_LOG_SCALE=has_ls, HD=hd, D_REL=dr, BLOCK_N=S.QREL_BLOCK_N), 4, 1,
            )

    # 6. Dual-KV ShortConv + K l2_clip + V RMSNorm fwd & 2-stage bwd
    for hd in (32, 64):
        for is_dyn in (False, True):
            sc = S._INV_SQRT9 if is_dyn else S._INV_SQRT5
            rec_check(
                f"dual_kv_sconv_norm_fwd hd={hd} dyn={int(is_dyn)}",
                S._dual_kv_sconv_norm_fwd_kernel,
                (
                    bf16, bf16, fp32, fp32,
                    fp32, fp32, fp32,
                    bf16, bf16,
                    272, 0, 4 * hd,
                    272, 0, 4 * hd,
                    1, 1, 1,
                    4 * hd, hd,
                    4 * hd, hd,
                    N, 4, 16.0, 1e-6, 1.0 / hd, sc,
                    is_dyn, hd, S.KV_BLOCK_N,
                ),
                dict(IS_DYNAMIC=is_dyn, HD=hd, BLOCK_N=S.KV_BLOCK_N), 4, 1,
            )
            rec_check(
                f"dual_kv_norm_bwd_recompute hd={hd} dyn={int(is_dyn)}",
                S._dual_kv_norm_bwd_recompute_kernel,
                (
                    bf16, bf16, fp32, fp32,
                    fp32, fp32, fp32,
                    bf16, bf16,
                    bf16, bf16,
                    bf16, bf16,
                    272, 0, 4 * hd,
                    272, 0, 4 * hd,
                    1, 1, 1,
                    4 * hd, hd,
                    4 * hd, hd,
                    4 * hd,
                    272, 272,
                    N, 4, 16.0, 1e-6, 1.0 / hd, sc,
                    is_dyn, hd, S.KV_BLOCK_N,
                ),
                dict(IS_DYNAMIC=is_dyn, HD=hd, BLOCK_N=S.KV_BLOCK_N), 4, 1,
            )
            rec_check(
                f"dual_kv_sconv_bwd hd={hd} dyn={int(is_dyn)}",
                S._dual_kv_sconv_bwd_kernel,
                (
                    bf16, bf16,
                    bf16, bf16, fp32, fp32,
                    fp32, fp32, fp32,
                    bf16, bf16, fp32, fp32,
                    4 * hd,
                    272, 0, 4 * hd,
                    272, 0, 4 * hd,
                    1, 1, 1,
                    272, 272,
                    N, 4, sc,
                    is_dyn, hd, S.KV_BLOCK_N, S.KV_BWD_TILES,
                ),
                dict(IS_DYNAMIC=is_dyn, HD=hd, BLOCK_N=S.KV_BLOCK_N, TILES=S.KV_BWD_TILES), S._kv_bwd_warps(hd, is_dyn), 1,
            )

    summary = dict(
        total_cubins=len(rows),
        all_zero_spill=bool(ok),
        max_regs=max(r["regs"] for r in rows),
        max_shared=max(r["shared"] for r in rows),
        max_stack=max(r["stack"] for r in rows),
        max_local=max(r["local"] for r in rows),
    )
    print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
    assert ok, "Register spill detected in SM90 cubin!"


if __name__ == "__main__":
    main()
