"""Compile all Hopper sm_90a PTX + cubin SASS specs of Area A3 v3.1 and assert 0 AST/PTX/SASS atomics and 0/0 ptxas/SASS register spills."""
from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
A3_PROD = os.path.join(HERE, "a3_v3_prod")
sys.path.insert(0, A3_PROD)
import triton  # noqa: E402
import triton.backends.nvidia.compiler as nc  # noqa: E402
from triton.backends.compiler import GPUTarget  # noqa: E402
from triton.compiler import ASTSource  # noqa: E402
import sr46_a3_inplace_fusions as S46  # noqa: E402


def main() -> None:
    # 1. AST zero-atomic audit across all 3 Area A3 modules
    for p in (
        os.path.join(A3_PROD, "sr46_a3_inplace_fusions.py"),
        os.path.join(A3_PROD, "sr20_full_attn_bwd.py"),
        os.path.join(HERE, "sr20_full_attn_bwd_host_minimal.py"),
    ):
        tree = ast.parse(open(p, encoding="utf-8").read(), filename=p)
        hits = [
            f"{os.path.basename(p)}:{getattr(n, 'lineno', 0)}"
            for n in ast.walk(tree)
            if (isinstance(n, ast.Attribute) and "atomic" in n.attr.lower())
            or (isinstance(n, ast.Name) and "atomic" in n.id.lower())
        ]
        assert not hits, f"AST atomic hit in {p}: {hits}"

    ptxas_bin = nc.get_ptxas(90).path
    bin_dir = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin")
    nvdisasm_bin = os.path.join(bin_dir, "nvdisasm")
    cuobjdump_bin = os.path.join(bin_dir, "cuobjdump")
    target = GPUTarget("cuda", 90, 32)
    pat_ptx_atom = re.compile(r"^\s*(?:@\S+\s+)?(?:atom|red)\.", re.MULTILINE)
    pat_sass_atom = re.compile(r"\b(?:ATOM|ATOMS|ATOMG|RED|REDG)\b")
    pat_sass_spill = re.compile(r"\b(?:STL|LDL)\b")
    pat_res = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")

    specs = [
        (
            "far_desc_cu",
            S46._far_desc_cu_kernel,
            {"CU": "*i32", "CU_Q": "*i32", "CU_K": "*i32", "USED": "*i32", "scu": "i32", "M": "i32", "N": "i32"},
            {"REL": 1024, "BLOCK": 256},
        ),
        (
            "far_grad_add3_1d_b2048",
            S46._far_grad_add3_1d_kernel,
            {"DQ": "*bf16", "DK": "*bf16", "DV": "*bf16", "DQ_F": "*bf16", "DK_F": "*bf16", "DV_F": "*bf16", "E_Q": "i32", "E_KV": "i32"},
            {"BLOCK": 2048},
        ),
    ]
    for label, H, KV, HD, BM, BH in (
        ("130m", 8, 2, 64, 8, 8),
        ("300m_v3", 12, 4, 64, 16, 4),
        ("520m", 16, 4, 64, 8, 8),
        ("1_2b", 16, 4, 128, 8, 4),
    ):
        for ss in (False, True):
            specs.append((
                f"far_merge_bh_{label}_ss{int(ss)}",
                S46._far_merge_inplace_bh_kernel,
                {"OUT": "*bf16", "LSE": "*fp32", "O_F": "*bf16", "LSE_F": "*fp32", "DOC_START": "*i32", "LSE_HN": "*fp32",
                 "son": "i32", "soh": "i32", "sln": "i32", "slh": "i32", "sofn": "i32", "sofh": "i32", "slfh": "i32", "slfn": "i32", "sds": "i32", "N": "i32"},
                {"H": H, "REL": 1024, "BM": BM, "BH": BH, "HD": HD, "SAVE_LSE_T": True, "SINGLE_SLICE": ss},
            ))
        for wdo in (False, True):
            specs.append((
                f"bwd_prep_bh_{label}_wdo{int(wdo)}",
                S46._bwd_prep_bh_kernel,
                {"DOUT": "*bf16", "OUT": "*bf16", "SINKS_F": "*fp32", "LSE": "*fp32", "DO_OUT": "*bf16", "DELTA": "*fp32", "DSINKS": "*fp32",
                 "sdon": "i32", "sdoh": "i32", "sdod": "i32", "son": "i32", "soh": "i32", "ssn": "i32", "ssh": "i32", "sln": "i32", "slh": "i32", "N": "i32"},
                {"H": H, "BM": BM, "BH": BH, "HD": HD, "WRITE_DO": wdo},
            ))
        h_grp = H // KV
        bhd = triton.next_power_of_2(h_grp * HD)
        bm_ga = max(1, 4096 // max(bhd, 1))
        specs.append((
            f"far_grad_add3_bh_{label}_bm{bm_ga}",
            S46._far_grad_add3_bh_kernel,
            {"DQ": "*bf16", "DK": "*bf16", "DV": "*bf16", "DQ_F": "*bf16", "DK_F": "*bf16", "DV_F": "*bf16", "DOC_START": "*i32", "DOC_END": "*i32",
             "sqn": "i32", "skn": "i32", "sqfn": "i32", "skfn": "i32", "sds": "i32", "sde": "i32", "N": "i32"},
            {"H_GRP": h_grp, "KV_GRP": 1, "REL": 1024, "BM": bm_ga, "BHD": bhd},
        ))

    for name, fn, sig, constexprs in specs:
        src = ASTSource(fn=fn, signature=sig, constexprs=constexprs)
        cc = triton.compile(src, target=target, options={"num_warps": 4})
        assert getattr(cc, "n_spills", 0) == 0, name
        ptx = cc.asm["ptx"]
        cubin = cc.asm["cubin"]
        atoms = pat_ptx_atom.findall(ptx)
        assert not atoms, f"Found atomic in PTX of {name}: {atoms}"
        with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
            ptx_p = os.path.join(td, "k.ptx")
            cub_p = os.path.join(td, "k.cubin")
            open(ptx_p, "w", encoding="utf-8").write(ptx)
            open(cub_p, "wb").write(cubin)
            out = subprocess.check_output(
                [ptxas_bin, "--gpu-name=sm_90a", "-v", "-o", "/dev/null", ptx_p],
                stderr=subprocess.STDOUT,
                text=True,
            )
            sass = subprocess.check_output([nvdisasm_bin, cub_p], text=True)
            res_txt = subprocess.check_output([cuobjdump_bin, "-res-usage", cub_p], text=True)
        m_sp = re.search(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads", out)
        m_rg = re.search(r"Used\s+(\d+)\s+registers", out)
        m_ru = pat_res.search(res_txt)
        sp_st = int(m_sp.group(1)) if m_sp else 0
        sp_ld = int(m_sp.group(2)) if m_sp else 0
        regs = int(m_rg.group(1)) if m_rg else -1
        assert sp_st == 0 and sp_ld == 0, f"ptxas spill in {name}: {out}"
        assert m_ru and int(m_ru.group(2)) == 0 and int(m_ru.group(4)) == 0, f"cuobjdump spill in {name}: {res_txt}"
        assert not pat_sass_atom.search(sass), f"SASS atomic in {name}"
        assert not pat_sass_spill.search(sass), f"SASS LDL/STL spill in {name}"
        print(f"{name:38s} regs={regs:3d} ptxas_spills=0/0 sass_atom=0 sass_ldl_stl=0 stack_local=0/0")
    print(f"ALL_{len(specs)}_SM90A_PTX_CUBIN_SASS_ZERO_SPILL_ZERO_ATOMIC_OK")


if __name__ == "__main__":
    main()
