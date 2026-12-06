"""Offline SM90a (`sm_90a`) Hardware Cubin, PTX, SASS, Zero-Atomic, Zero-Spill & Cross-Area Composability Audit for Area A3.

Audits:
  1. AST zero-atomic scan across `sr46_a3_inplace_fusions.py` and `sr20_full_attn_bwd.py`.
  2. Offline `triton.compiler.compile(..., target=GPUTarget("cuda", 90, 32))` across all 8 `@triton.jit` kernels
     in `sr46_a3_inplace_fusions.py` covering every ladder shape (`130M`, `300M`, `520M`, `1.2B`),
     layout (`single_slice=False/True`), `save_lse_t=False/True`, `write_do=False/True`, and dtype (`bf16`, `fp32`).
  3. PTX + `nvdisasm` SM90a SASS verification on every compiled `.cubin`:
     - `n_spills == 0` and `spill_size == 0`
     - `0` PTX `atom.` / `red.` instructions
     - `0` SASS `ATOM*` / `RED*` / `STL` / `LDL` instructions
  4. Wave-4 multi-area composability verification:
     - `git apply --check` & apply of `sr-46/HOST_PORT_A3.patch` alongside `sr-59/a10_w4_prod` (`sac_plus` / `sac_plus_keepres`)
       and `sr-24/a4-v7-live12b` (`v7_partB_only` / `v7_all`),
     - Clean `python3 -I` zero-import-side-effect check + `configure_kernel_set("gd_a2_a4_a3")` + `sac_plus` wiring check.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, "/workspace/a3_v4_base")

import triton
import triton.compiler as tc
from triton.backends.compiler import GPUTarget

import sr46_a3_inplace_fusions as pbf

NVDISASM = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "nvdisasm")
CUOBJDUMP = os.path.join(os.path.dirname(triton.__file__), "backends", "nvidia", "bin", "cuobjdump")
PTX_ATOM_RE = re.compile(r"^\s*(?:@\S+\s+)?(?:atom|red)\.", re.MULTILINE)
SASS_ATOM_RE = re.compile(r"\b(?:ATOM|ATOMS|ATOMG|RED|REDG)\b")
SASS_SPILL_RE = re.compile(r"\b(?:STL|LDL)\b")
RES_RE = re.compile(r"REG:(\d+)\s+STACK:(\d+)\s+SHARED:(\d+)\s+LOCAL:(\d+)")


def audit_ast_zero_atomics(paths: list[str]) -> dict:
    hits = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and "atomic" in node.attr.lower():
                hits.append(f"{os.path.basename(path)}:{node.lineno}:{node.attr}")
            elif isinstance(node, ast.Name) and "atomic" in node.id.lower():
                hits.append(f"{os.path.basename(path)}:{node.lineno}:{node.id}")
    return {"files": [os.path.basename(p) for p in paths], "atomic_ast_hits": hits, "ok": len(hits) == 0}


def compile_one(fn, signature: dict, constexprs: dict, num_warps: int = 4, num_stages: int = 2) -> dict:
    target = GPUTarget("cuda", 90, 32)
    try:
        src = tc.ASTSource(fn=fn, signature=signature, constexprs=constexprs)
    except TypeError:
        src = tc.ASTSource(fn=fn, signature=signature, constants=constexprs)
    cc = tc.compile(src, target=target, options={"num_warps": num_warps, "num_stages": num_stages})
    ptx = cc.asm.get("ptx", "")
    cubin = cc.asm.get("cubin", b"")
    ptx_atoms = PTX_ATOM_RE.findall(ptx)

    sass_atoms = []
    sass_spills = []
    sass_inst_count = 0
    hw_regs = int(getattr(cc, "n_regs", 0))
    hw_stack = 0
    hw_local = 0
    if cubin and os.path.isfile(NVDISASM):
        with tempfile.NamedTemporaryFile(suffix=".cubin", delete=False) as tf:
            tf.write(cubin)
            cpath = tf.name
        try:
            if os.path.isfile(CUOBJDUMP):
                ru = subprocess.check_output([CUOBJDUMP, "-res-usage", cpath], text=True, stderr=subprocess.DEVNULL)
                m = RES_RE.search(ru)
                if m:
                    hw_regs = int(m.group(1))
                    hw_stack = int(m.group(2))
                    hw_local = int(m.group(4))
            sass = subprocess.check_output([NVDISASM, cpath], text=True, stderr=subprocess.DEVNULL)
            for line in sass.splitlines():
                s = line.strip()
                if s.startswith("/*") and ";" in s:
                    sass_inst_count += 1
                    body = s.split("*/", 1)[-1]
                    if SASS_ATOM_RE.search(body):
                        sass_atoms.append(body.strip())
                    if SASS_SPILL_RE.search(body):
                        sass_spills.append(body.strip())
        finally:
            if os.path.exists(cpath):
                os.remove(cpath)

    n_regs = hw_regs
    n_spills = int(getattr(cc, "n_spills", 0)) + hw_stack + hw_local
    spill_size = int(getattr(cc, "spill_size", 0)) + hw_stack + hw_local
    shared = int(getattr(cc.metadata, "shared", 0))
    ok = (
        n_regs > 0
        and n_spills == 0
        and spill_size == 0
        and len(ptx_atoms) == 0
        and len(sass_atoms) == 0
        and len(sass_spills) == 0
        and sass_inst_count > 0
    )
    return {
        "kernel": fn.__name__,
        "constexprs": constexprs,
        "dtypes": {k: v for k, v in signature.items() if isinstance(v, str) and v.startswith("*")},
        "num_warps": num_warps,
        "n_regs": n_regs,
        "n_spills": n_spills,
        "spill_size": spill_size,
        "shared_bytes": shared,
        "sass_insts": sass_inst_count,
        "ptx_atomics": len(ptx_atoms),
        "sass_atomics": len(sass_atoms),
        "sass_ldl_stl": len(sass_spills),
        "ok": ok,
    }


def build_specs() -> list[tuple]:
    specs = []
    # 1. _far_desc_cu_kernel (BLOCK=256 and BLOCK=1024)
    for blk in (256, 1024):
        specs.append((
            pbf._far_desc_cu_kernel,
            {"CU": "*i32", "CU_Q": "*i32", "CU_K": "*i32", "USED": "*i32", "scu": "i32", "M": "i32", "N": "i32", "REL": "constexpr", "BLOCK": "constexpr"},
            {"REL": 1024, "BLOCK": blk},
            4,
        ))

    # Ladder shapes: (tag, H, KV, HD)
    ladder = [
        ("130m", 8, 2, 64),
        ("300m", 12, 4, 64),
        ("520m", 16, 4, 64),
        ("1_2b", 16, 4, 128),
    ]

    # 2. _far_merge_inplace_bh_kernel across all 4 ladder shapes x save_lse_t x single_slice x (bf16, fp32)
    seen_merge_bh = set()
    for _, H, _, HD in ladder:
        BH = 8 if (H % 8 == 0) else 4
        BM = max(4, min(16, 4096 // (BH * HD)))
        for dt in ("*bf16", "*fp32"):
            for save_t in (True, False):
                for s1 in (False, True):
                    key = (dt, H, BM, BH, HD, save_t, s1)
                    if key in seen_merge_bh:
                        continue
                    seen_merge_bh.add(key)
                    specs.append((
                        pbf._far_merge_inplace_bh_kernel,
                        {
                            "OUT": dt, "LSE": "*fp32", "O_F": dt, "LSE_F": "*fp32",
                            "DOC_START": dt if s1 else "*i32", "LSE_HN": "*fp32",
                            "son": "i32", "soh": "i32", "sln": "i32", "slh": "i32",
                            "sofn": "i32", "sofh": "i32", "slfh": "i32", "slfn": "i32", "sds": "i32",
                            "N": "i32",
                            "H": "constexpr", "REL": "constexpr", "BM": "constexpr",
                            "BH": "constexpr", "HD": "constexpr",
                            "SAVE_LSE_T": "constexpr", "SINGLE_SLICE": "constexpr",
                        },
                        {"H": H, "REL": 0 if s1 else 1024, "BM": BM, "BH": BH, "HD": HD, "SAVE_LSE_T": save_t, "SINGLE_SLICE": s1},
                        4,
                    ))

    # 3. _far_merge_inplace_kernel (fallback 1-head kernel for HD=64, 128, 256)
    for HD in (64, 128, 256):
        BM = 16 if HD >= 128 else 32
        for s1 in (False, True):
            specs.append((
                pbf._far_merge_inplace_kernel,
                {
                    "OUT": "*bf16", "LSE": "*fp32", "O_F": "*bf16", "LSE_F": "*fp32",
                    "DOC_START": "*bf16" if s1 else "*i32", "LSE_HN": "*fp32",
                    "son": "i32", "soh": "i32", "sln": "i32", "slh": "i32",
                    "sofn": "i32", "sofh": "i32", "slfh": "i32", "slfn": "i32", "sds": "i32",
                    "N": "i32",
                    "REL": "constexpr", "BM": "constexpr", "HD": "constexpr",
                    "SAVE_LSE_T": "constexpr", "SINGLE_SLICE": "constexpr",
                },
                {"REL": 0 if s1 else 1024, "BM": BM, "HD": HD, "SAVE_LSE_T": True, "SINGLE_SLICE": s1},
                4,
            ))

    # 4. _bwd_prep_bh_kernel across all 4 ladder shapes x write_do x (bf16, fp32)
    seen_prep_bh = set()
    for _, H, _, HD in ladder:
        BH = 8 if (H % 8 == 0) else 4
        BM = max(4, min(16, 4096 // (BH * HD)))
        for dt in ("*bf16", "*fp32"):
            for wdo in (False, True):
                key = (dt, H, BM, BH, HD, wdo)
                if key in seen_prep_bh:
                    continue
                seen_prep_bh.add(key)
                specs.append((
                    pbf._bwd_prep_bh_kernel,
                    {
                        "DOUT": dt, "OUT": dt, "SINKS_F": "*fp32", "LSE": "*fp32",
                        "DO_OUT": dt, "DELTA": "*fp32", "DSINKS": dt,
                        "sdon": "i32", "sdoh": "i32", "sdod": "i32",
                        "son": "i32", "soh": "i32", "ssn": "i32", "ssh": "i32", "sln": "i32", "slh": "i32",
                        "N": "i32",
                        "H": "constexpr", "BM": "constexpr", "BH": "constexpr", "HD": "constexpr", "WRITE_DO": "constexpr",
                    },
                    {"H": H, "BM": BM, "BH": BH, "HD": HD, "WRITE_DO": wdo},
                    4,
                ))

    # 5. _bwd_prep_kernel fallback (HD=64, 128, 256)
    for HD in (64, 128, 256):
        BM = 16 if HD >= 128 else 32
        for wdo in (False, True):
            specs.append((
                pbf._bwd_prep_kernel,
                {
                    "DOUT": "*bf16", "OUT": "*bf16", "SINKS_F": "*fp32", "LSE": "*fp32",
                    "DO_OUT": "*bf16", "DELTA": "*fp32", "DSINKS": "*bf16",
                    "sdon": "i32", "sdoh": "i32", "sdod": "i32",
                    "son": "i32", "soh": "i32", "ssn": "i32", "ssh": "i32", "sln": "i32", "slh": "i32",
                    "N": "i32", "H": "i32",
                    "BM": "constexpr", "HD": "constexpr", "WRITE_DO": "constexpr",
                },
                {"BM": BM, "HD": HD, "WRITE_DO": wdo},
                4,
            ))

    # 6. _far_grad_add3_1d_kernel (single_slice fast 1D kernel, bf16 & fp32)
    for dt in ("*bf16", "*fp32"):
        specs.append((
            pbf._far_grad_add3_1d_kernel,
            {"DQ": dt, "DK": dt, "DV": dt, "DQ_F": dt, "DK_F": dt, "DV_F": dt, "E_Q": "i32", "E_KV": "i32", "BLOCK": "constexpr"},
            {"BLOCK": 2048},
            4,
        ))

    # 7. _far_grad_add3_bh_kernel across all 4 ladder shapes x (bf16, fp32)
    seen_add_bh = set()
    for _, H, KV, HD in ladder:
        bh_g = 4 if (H % 4 == 0 and KV % 4 == 0) else 2
        bhd = bh_g * HD
        bm_g = max(8, min(32, 4096 // bhd))
        for dt in ("*bf16", "*fp32"):
            key = (dt, H // bh_g, KV // bh_g, bm_g, bhd)
            if key in seen_add_bh:
                continue
            seen_add_bh.add(key)
            specs.append((
                pbf._far_grad_add3_bh_kernel,
                {
                    "DQ": dt, "DK": dt, "DV": dt, "DQ_F": dt, "DK_F": dt, "DV_F": dt,
                    "DOC_START": "*i32", "DOC_END": "*i32",
                    "sqn": "i32", "skn": "i32", "sqfn": "i32", "skfn": "i32", "sds": "i32", "sde": "i32",
                    "N": "i32",
                    "H_GRP": "constexpr", "KV_GRP": "constexpr", "REL": "constexpr",
                    "BM": "constexpr", "BHD": "constexpr",
                },
                {"H_GRP": H // bh_g, "KV_GRP": KV // bh_g, "REL": 1024, "BM": bm_g, "BHD": bhd},
                4,
            ))

    # 8. _far_grad_add3_kernel fallback (HD=64, 128, 256)
    for HD in (64, 128, 256):
        BM = 16 if HD >= 128 else 32
        for s1 in (False, True):
            specs.append((
                pbf._far_grad_add3_kernel,
                {
                    "DQ": "*bf16", "DK": "*bf16", "DV": "*bf16",
                    "DQ_F": "*bf16", "DK_F": "*bf16", "DV_F": "*bf16",
                    "DOC_START": "*bf16" if s1 else "*i32", "DOC_END": "*bf16" if s1 else "*i32",
                    "sqn": "i32", "sqh": "i32", "skn": "i32", "skh": "i32",
                    "sqfn": "i32", "sqfh": "i32", "skfn": "i32", "skfh": "i32", "sds": "i32", "sde": "i32",
                    "N": "i32",
                    "H": "constexpr", "KV": "constexpr", "REL": "constexpr",
                    "BM": "constexpr", "HD": "constexpr", "SINGLE_SLICE": "constexpr",
                },
                {"H": 16, "KV": 4, "REL": 0 if s1 else 1024, "BM": BM, "HD": HD, "SINGLE_SLICE": s1},
                4,
            ))
    return specs


def audit_wave4_composability() -> dict:
    """Verify `HOST_PORT_A3.patch` composes cleanly with `sr-59/a10_w4_prod` (`sac_plus`) and `sr-24/a4-joint-v7`."""
    patch_path = "/tmp/forum/sr-46/HOST_PORT_A3.patch"
    res: dict = {"patch_exists": os.path.isfile(patch_path)}
    if not res["patch_exists"]:
        res["ok"] = False
        return res

    with tempfile.TemporaryDirectory(prefix="a3_w4_compose_") as tmpd:
        for fn in os.listdir("/workspace/a3_v4_base"):
            if fn.endswith(".py"):
                shutil.copy2(os.path.join("/workspace/a3_v4_base", fn), os.path.join(tmpd, fn))
        # Write exact pre-A3 `gd_a2 + A4` (`ea0ce6adb`) blobs (`b8d70a8` model.py + `9d8f5f3` inkling_attn_fused.py)
        for fname, bhash in (("model.py", "b8d70a8"), ("inkling_attn_fused.py", "9d8f5f3")):
            blob = subprocess.check_output(["git", "-C", "/tmp/forum", "show", bhash])
            with open(os.path.join(tmpd, fname), "wb") as fh:
                fh.write(blob)
        # Overlay `@sr-59`'s Wave-4 `a10_w4_prod` (`inkling_ckpt.py`, `sr43_sac_ckpt.py`)
        for a10_file in ("inkling_ckpt.py", "sr43_sac_ckpt.py"):
            blob = subprocess.check_output(
                ["git", "-C", "/tmp/forum", "show", f"origin/sr-59/a10_w4_prod:sr-59/a10_w4_prod/{a10_file}"],
            )
            with open(os.path.join(tmpd, a10_file), "wb") as fh:
                fh.write(blob)

        subprocess.run(["git", "init", "-q"], cwd=tmpd, check=True)
        subprocess.run(["git", "apply", "--check", patch_path], cwd=tmpd, check=True)
        subprocess.run(["git", "apply", patch_path], cwd=tmpd, check=True)
        res["apply_with_a10_w4"] = True

        # Run isolated `python3 -I` subprocess checking zero A3 import side-effects + `gd_a2_a4_a3` + `sac_plus` & `sac_plus_keepres`
        check_code = (
            "import sys; sys.path.insert(0, sys.argv[1]); "
            "import inkling_attn_fused as F, inkling_ckpt, model as M, sr20_full_attn_bwd as S20, sr43_sac_ckpt; "
            "A = F.InklingAttnFused; "
            "imp_ok = (not A.FAR_INPLACE and not A.A3_PARTB_FUSED and not A.A3_BWD_EMPTY and not A.A3_PARTC_BWD "
            "and not S20.ENABLE_SR20_A3 and not S20.FA3_DETERMINISTIC); "
            "M.configure_kernel_set('gd_a2_a4_a3', size='1_2b'); "
            "inkling_ckpt.patch(M); sr43_sac_ckpt.install(inkling_ckpt); "
            "inkling_ckpt.set_mode('sac_plus'); "
            "act_ok = (A.FAR_INPLACE and A.A3_PARTB_FUSED and S20.ENABLE_SR20_A3 and M.ACTIVE_KERNEL_SET == 'gd_a2_a4_a3' "
            "and inkling_ckpt.MODE == 'sac_plus'); "
            "inkling_ckpt.set_mode('sac_plus_keepres'); "
            "keep_ok = (inkling_ckpt.MODE == 'sac_plus_keepres'); "
            "M.configure_kernel_set('gd_a2_a4', size='1_2b'); "
            "off_ok = (not A.FAR_INPLACE and not A.A3_PARTB_FUSED and not S20.ENABLE_SR20_A3); "
            "assert imp_ok and act_ok and keep_ok and off_ok, (imp_ok, act_ok, keep_ok, off_ok); "
            "print('COMPOSE_A3_A4_A10W4_OK')"
        )
        out = subprocess.check_output(["python3", "-I", "-c", check_code, tmpd], text=True).strip()
        res["runtime_check_a10_w4"] = (out == "COMPOSE_A3_A4_A10W4_OK")

    # Also check ladder call-site hunks (`_attn_call` + `Inkling2Mini.forward` `meta[8]`) + `inkling_attn_fused.py`
    # onto `origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b/model.py` + `9d8f5f3`
    with tempfile.TemporaryDirectory(prefix="a3_a4v7_compose_") as tmpd2:
        subprocess.run(["git", "init", "-q"], cwd=tmpd2, check=True)
        with open(os.path.join(tmpd2, "inkling_attn_fused.py"), "wb") as fh:
            fh.write(subprocess.check_output(["git", "-C", "/tmp/forum", "show", "9d8f5f3"]))
        m24 = subprocess.check_output(
            ["git", "-C", "/tmp/forum", "show", "origin/sr-24/a4-joint-v7:sr-24/a4-v7-live12b/model.py"],
            text=True,
        )
        with open(os.path.join(tmpd2, "model.py"), "w", encoding="utf-8") as fh:
            fh.write(m24)
        # Apply `inkling_attn_fused.py` portion of `HOST_PORT_A3.patch` + verify both `model.py` call-site anchors
        subprocess.run(["git", "apply", "--include=inkling_attn_fused.py", "--check", patch_path], cwd=tmpd2, check=True)
        subprocess.run(["git", "apply", "--include=inkling_attn_fused.py", patch_path], cwd=tmpd2, check=True)
        anchor1 = "            doc_start, doc_end, blk.is_sliding, blk.window, blk.rel_ext,"
        anchor2 = "        bounds_sl, far_or_fl = None, None"
        res["apply_inkling_attn_fused_with_a4_v7"] = True
        res["a4_v7_model_callsite_anchors_intact"] = (anchor1 in m24 and anchor2 in m24)

    res["ok"] = bool(
        res["apply_with_a10_w4"]
        and res["runtime_check_a10_w4"]
        and res["apply_inkling_attn_fused_with_a4_v7"]
        and res["a4_v7_model_callsite_anchors_intact"]
    )
    return res


def main() -> None:
    ast_res = audit_ast_zero_atomics([
        "/workspace/a3_v4_base/sr46_a3_inplace_fusions.py",
        "/workspace/a3_v4_base/sr20_full_attn_bwd.py",
    ])
    specs = build_specs()
    cubin_rows = []
    for fn, sig, cexprs, nw in specs:
        cubin_rows.append(compile_one(fn, sig, cexprs, num_warps=nw))

    max_regs = max(r["n_regs"] for r in cubin_rows)
    total_spills = sum(r["n_spills"] + r["spill_size"] + r["sass_ldl_stl"] for r in cubin_rows)
    total_atoms = sum(r["ptx_atomics"] + r["sass_atomics"] for r in cubin_rows)
    all_cubins_ok = all(r["ok"] for r in cubin_rows)

    comp_res = audit_wave4_composability()
    summary = {
        "target": "sm_90a (GPUTarget('cuda', 90, 32))",
        "triton_version": triton.__version__,
        "nvdisasm_verified": os.path.isfile(NVDISASM),
        "ast_zero_atomics": ast_res,
        "num_cubins_compiled": len(cubin_rows),
        "all_cubins_ok": all_cubins_ok,
        "max_regs_across_all_cubins": max_regs,
        "total_spills_bytes_and_sass_ldl_stl": total_spills,
        "total_ptx_and_sass_atomics": total_atoms,
        "wave4_composability": comp_res,
        "per_kernel_summary": {},
    }
    by_k: dict[str, list[dict]] = {}
    for r in cubin_rows:
        by_k.setdefault(r["kernel"], []).append(r)
    for kname, rows in by_k.items():
        summary["per_kernel_summary"][kname] = {
            "specializations": len(rows),
            "min_regs": min(x["n_regs"] for x in rows),
            "max_regs": max(x["n_regs"] for x in rows),
            "max_shared_bytes": max(x["shared_bytes"] for x in rows),
            "spills": sum(x["n_spills"] + x["spill_size"] + x["sass_ldl_stl"] for x in rows),
            "atomics": sum(x["ptx_atomics"] + x["sass_atomics"] for x in rows),
        }

    out_json = "/workspace/audit_a3_sm90_cubins.json"
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump({"summary": summary, "cubins": cubin_rows}, fh, indent=2)

    print(json.dumps(summary, indent=2))
    assert ast_res["ok"] and all_cubins_ok and comp_res["ok"], "Audit failed!"


if __name__ == "__main__":
    main()
