#!/usr/bin/env python3
"""Offline Hopper `sm_90a` PTX & `ptxas -v` audit for Wave-2 Unified Area A9:
  - Part B v8.1 (`sr27_comm_ag.py`): `_bucket_unpack_multitile_kernel` (1D `ANY_TRANS=False`, 2D `ANY_TRANS=True`,
    `b0_l0` / `b0_rest` / `b0` / `b1` / `b2_fast` `64x64` / `b2_tail` `16x64`, `ALL_DST_FP32=False/True`),
    `_fold_head_active_quads_kernel` (`num_warps=1`, BF16 & FP32), `_bucket_unpack_params_kernel`, `_fold_head_surface_kernel`
  - Part A v5 (`sr54_comm_rs.py`): `_bucket_pack_grads_2d_kernel`, `_scatter_and_sq_1d_kernel` (`w2_fused_scatter`)
  - Part C v3.1 (`sr36_zero1_adam.py`): `_sr36_partial_sq_2group_kernel`, `_sr36_reduce_partials_2group_kernel`,
    `_sr36_clipped_adamw_2group_kernel`

Compiles every specialization across all 4 official Inkling 2 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) to
actual Hopper `sm_90a` PTX + cubin via `triton.compile(ASTSource(...), target=GPUTarget("cuda", 90, 64))` and
`ptxas --gpu-name=sm_90a -v`, verifying:
  1. `0` `atom.` and `0` `red.` PTX instructions across every specialization.
  2. `0` bytes spill stores and `0` bytes spill loads (`0/0` register spills) across every specialization.
  3. 128-bit `v4.b32` global load/store vectorization on aligned SM90 streaming paths.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True

DROPIN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "a9_ladder_dropin")
MAINLINE_DIR = "/opt/start/mainline/v1_130m"
for p in (MAINLINE_DIR, DROPIN_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import triton
from triton.backends.compiler import GPUTarget
from triton.backends.nvidia.compiler import get_ptxas
from triton.compiler import ASTSource

import sr27_comm_ag as SR27
import sr36_zero1_adam as SR36
import sr54_comm_rs as SR54

TARGET_SM90A = GPUTarget("cuda", 90, 64)
PTXAS_BIN = get_ptxas(90).path

ATOM_RE = re.compile(r"^\s*(?:@\S+\s+)?(atom|red)\.", re.MULTILINE)
SPILL_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads")
REG_RE = re.compile(r"Used\s+(\d+)\s+registers")
V4_LD_RE = re.compile(r"ld\.global[^\n]*\.v4\.b32")
V4_ST_RE = re.compile(r"st\.global[^\n]*\.v4\.b32")


def compile_and_audit(
    label: str,
    fn,
    arg_types: list[str],
    constexprs: dict[str, object],
    num_warps: int = 4,
    num_stages: int = 2,
    expect_v4: bool = False,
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
    v4_lds = len(V4_LD_RE.findall(ptx))
    v4_sts = len(V4_ST_RE.findall(ptx))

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
    ptxas_log = (proc.stdout or "") + "\n" + (proc.stderr or "")
    spills = SPILL_RE.findall(ptxas_log)
    regs = REG_RE.findall(ptxas_log)
    spill_stores = sum(int(a) for a, _ in spills)
    spill_loads = sum(int(b) for _, b in spills)
    reg_cnt = int(regs[0]) if regs else -1

    assert len(atom_hits) == 0, f"{label}: unexpected PTX atomics/reductions {atom_hits}"
    assert spill_stores == 0 and spill_loads == 0, f"{label}: spills=({spill_stores}, {spill_loads})"
    if expect_v4:
        assert v4_lds > 0 and v4_sts > 0, f"{label}: expected v4.b32 loads/stores, got ld={v4_lds}, st={v4_sts}"

    return {
        "label": label,
        "regs": reg_cnt,
        "spill_stores": spill_stores,
        "spill_loads": spill_loads,
        "atoms": len(atom_hits),
        "v4_ld": v4_lds,
        "v4_st": v4_sts,
    }


def _log2_steps(n: int) -> int:
    return max(1, (n - 1).bit_length()) if n > 1 else 1


def main() -> int:
    # Official Inkling 2 4-rung ladder shapes: (name, layers, hidden, inter)
    ladder = [
        ("130M", 12, 512, 1536),
        ("300M", 16, 768, 2304),
        ("520M", 20, 1024, 3072),
        ("1.2B", 18, 2048, 6144),
    ]
    results: list[dict] = []

    # ------------------------------------------------------------------
    # 1. Part B v8.1 (`sr27_comm_ag.py`): Unpack & Active-Quad Fold
    # ------------------------------------------------------------------
    unpack_rt = ["*i64", "*i64", "*i32", "*i32", "i32"]
    for name, n_layers, d_hid, d_inter in ladder:
        # Wave-2 split `b0_L0` (3 MLP matrices in layer 0) + `b0_rest` (3 * (L-1) MLP matrices) + monolithic `b0` (3 * L)
        mlp_tiles_per_mat = (d_inter // 64) * (d_hid // 64)
        bucket_cases = [
            (f"sr27.unpack_b0_l0[{name}]", 3, 3 * mlp_tiles_per_mat, 64, 64, True, True, False),
            (
                f"sr27.unpack_b0_rest[{name}]",
                3 * (n_layers - 1),
                3 * (n_layers - 1) * mlp_tiles_per_mat,
                64,
                64,
                True,
                True,
                False,
            ),
            (f"sr27.unpack_b0_full[{name}]", 3 * n_layers, 3 * n_layers * mlp_tiles_per_mat, 64, 64, True, True, False),
            # `b1`: Q + O (2 * L matrices, square `D x D`, non-transposed -> 0-smem 1D `ANY_TRANS=False` v4.b32 fast path!)
            (
                f"sr27.unpack_b1_1d[{name}]",
                2 * n_layers,
                2 * n_layers * ((d_hid // 64) ** 2),
                64,
                64,
                True,
                False,
                False,
            ),
            # `b2_fast`: K + V + 64-aligned attention matrices (`64x64`, `ALL_ALIGNED_64=True`)
            (f"sr27.unpack_b2_fast[{name}]", 3 * n_layers, 3 * n_layers * 16, 64, 64, True, True, False),
            # `b2_tail`: `<64`-row `sconv`/`rel_proj` matrices (`16x64`, `ALL_ALIGNED_64=False`, `ALL_DST_FP32=False` mixed BF16/FP32)
            (f"sr27.unpack_b2_tail[{name}]", 4 * n_layers, 4 * n_layers * 8, 16, 64, False, True, False),
            # Pure FP32 destination specialization (`ALL_DST_FP32=True`)
            (f"sr27.unpack_fp32dst[{name}]", 2 * n_layers, 2 * n_layers * 16, 64, 64, True, True, True),
        ]
        for label, n_mats, tot_tiles, bm, bn, al64, any_tr, dst_fp32 in bucket_cases:
            tpc = SR27.choose_tiles_per_cta(tot_tiles)
            nw = 4 if (al64 or bm <= 16) else 8
            results.append(
                compile_and_audit(
                    label,
                    SR27._bucket_unpack_multitile_kernel,
                    unpack_rt,
                    {
                        "N_MATS": n_mats,
                        "LOG2_STEPS": _log2_steps(n_mats),
                        "SRC_BF16": True,
                        "ALL_DST_FP32": dst_fp32,
                        "BLOCK_M": bm,
                        "BLOCK_N": bn,
                        "TILES_PER_CTA": tpc,
                        "ALL_ALIGNED_64": al64,
                        "ANY_TRANS": any_tr,
                    },
                    num_warps=nw,
                    expect_v4=al64,
                )
            )

        # `_fold_head_active_quads_kernel` (`num_warps=1`, BF16 & FP32)
        s1, s2, s3 = d_hid // 2, (3 * d_hid) // 4, (7 * d_hid) // 8
        block_d = min(128, max(16, triton.next_power_of_2(s2 - s1)))
        for ptr_ty, sfx in (("*bf16", "bf16"), ("*fp32", "fp32")):
            results.append(
                compile_and_audit(
                    f"sr27.fold_head_quads[{name},{sfx}]",
                    SR27._fold_head_active_quads_kernel,
                    [ptr_ty, "*i32"],
                    {"D_STRIDE": d_hid, "S1": s1, "S2": s2, "S3": s3, "BLOCK_D": block_d},
                    num_warps=1,
                    expect_v4=(d_hid >= 1024 if sfx == "bf16" else (s2 - s1) >= 128 and ((s2 - s1) % 128 == 0)),
                )
            )

    # Also audit legacy `_bucket_unpack_params_kernel` and `_fold_head_surface_kernel` in `sr27_comm_ag.py`
    results.append(
        compile_and_audit(
            "sr27.unpack_params_legacy[1.2B]",
            SR27._bucket_unpack_params_kernel,
            ["*i64", "*i64", "*i32", "*i32"],
            {
                "N_MATS": 54,
                "LOG2_STEPS": _log2_steps(54),
                "SRC_BF16": True,
                "ALL_DST_FP32": False,
                "BLOCK_M": 64,
                "BLOCK_N": 64,
            },
            num_warps=4,
        )
    )
    results.append(
        compile_and_audit(
            "sr27.fold_head_surface_legacy[1.2B]",
            SR27._fold_head_surface_kernel,
            ["*bf16", "*i64"],
            {"D_STRIDE": 2048, "S1": 1024, "S2": 1536, "S3": 1792, "BLOCK_D": 128},
            num_warps=4,
        )
    )

    # ------------------------------------------------------------------
    # 2. Part A v5 (`sr54_comm_rs.py`): Pack & `w2_fused_scatter`
    # ------------------------------------------------------------------
    pack_rt = ["*fp32", "*i64", "*i32", "*i32", "*i32", "*i32", "*i8", "*i64", "i32"]
    scatter_rt = ["*i64", "*i64", "*i32", "*i32", "*i8", "*fp64", "i32"]
    for name, n_layers, d_hid, d_inter in ladder:
        lpb = SR54.default_layers_per_bucket(n_layers)
        # Bulk multi-layer bucket & L0 tail single-layer bucket
        for b_tag, b_layers in (("bulk", lpb), ("tail_l0", 1)):
            n_mats = 9 * b_layers
            tot_tiles = b_layers * (3 * (d_inter // 64) * (d_hid // 64) + 4 * ((d_hid // 64) ** 2))
            tpc = SR54.choose_pack_tiles_per_cta(tot_tiles)
            results.append(
                compile_and_audit(
                    f"sr54.pack_grads_2d[{name},{b_tag}]",
                    SR54._bucket_pack_grads_2d_kernel,
                    pack_rt,
                    {
                        "N_MATS": n_mats,
                        "LOG2_STEPS": _log2_steps(n_mats),
                        "BLOCK": SR54.BLOCK_PACK,
                        "TILES_PER_CTA": tpc,
                    },
                    num_warps=4,
                    expect_v4=True,
                )
            )

        # Wave-2 `_scatter_and_sq_1d_kernel`: prefix, tail, and full plans
        owned_total = max(2, (9 * n_layers + 7) // 8)
        owned_tail = max(1, (9 + 7) // 8)
        owned_prefix = max(1, owned_total - owned_tail)
        elems_per_owned = d_inter * d_hid
        for s_tag, n_own in (("prefix", owned_prefix), ("tail", owned_tail), ("full", owned_total)):
            tot_chunks = max(1, (n_own * elems_per_owned) // SR54.SCATTER_CHUNK)
            cpc = SR54.choose_scatter_chunks_per_cta(tot_chunks)
            results.append(
                compile_and_audit(
                    f"sr54.scatter_sq_1d[{name},{s_tag}]",
                    SR54._scatter_and_sq_1d_kernel,
                    scatter_rt,
                    {
                        "N_OWNED": n_own,
                        "LOG2_STEPS": _log2_steps(n_own),
                        "CHUNK": SR54.SCATTER_CHUNK,
                        "CHUNKS_PER_CTA": cpc,
                    },
                    num_warps=4,
                    expect_v4=True,
                )
            )

    # ------------------------------------------------------------------
    # 3. Part C v3.1 (`sr36_zero1_adam.py`): 2-Group ZeRO-1 Clipped AdamW
    # ------------------------------------------------------------------
    results.append(
        compile_and_audit(
            "sr36.reduce_partials_2group",
            SR36._sr36_reduce_partials_2group_kernel,
            ["*fp64", "*fp64", "i32", "i32"],
            {"BLOCK_RED": 512},
            num_warps=4,
        )
    )
    for name, _nl, d_hid, _di in ladder:
        emb_sh_numel = 8192 * d_hid
        n_tiles_emb = (emb_sh_numel + 8192 - 1) // 8192
        n_upd_emb = (emb_sh_numel + 1024 - 1) // 1024
        results.append(
            compile_and_audit(
                f"sr36.partial_sq_2group[{name}]",
                SR36._sr36_partial_sq_2group_kernel,
                ["*fp32", "*fp32", "*fp64", "i32", "i32"],
                {"N_TILES_EMB": n_tiles_emb, "TILE": 8192, "BLOCK": 1024},
                num_warps=4,
            )
        )
        for write_step in (True, False):
            results.append(
                compile_and_audit(
                    f"sr36.clipped_adamw_2group[{name},ws={int(write_step)}]",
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

    max_regs = max(r["regs"] for r in results)
    for r in results:
        print(
            f"  [PASS] {r['label']:<42s} regs={r['regs']:3d}  "
            f"spills={r['spill_stores']}/{r['spill_loads']}  atoms={r['atoms']}  "
            f"v4_ld={r['v4_ld']:2d} v4_st={r['v4_st']:2d}"
        )
    print(
        f"A9_W2_SM90A_PTX_AUDIT_OK: {len(results)}/{len(results)} specializations "
        f"(0 atoms, 0 spills, max_regs={max_regs})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
