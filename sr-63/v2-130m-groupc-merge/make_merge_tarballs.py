#!/usr/bin/env python3
"""
Deterministic builder for Group C [V2][130m] MERGE, 60s 8-GPU smoke, and coupled LOO tarballs.
Uses `./base_fast/` + `./opt_kernels/` (`nanotb/639` 185.2 ms/step 8-way Group D exact-math stack
`G1+G2+G2b+G3+G4+G5+G6+G7` + `torch.inference_mode()` `_version` guard) with:
  1. Post-`parse_args()` `_args.seed = int(seed)` assignment (`README.md §2.3`), preventing
     `nanotb.judge`'s explicit `--seed 0` CLI argument (`judge.py:227`) from overwriting `seed = 1`.
  2. Default `budget.json` = `{"test_time_adaptation": false}` matching `/opt/start/mainline/v1_130m/budget.json`
     (runs to exact `total_steps = stream.n // B` under `hard_wall_s = job_s - 600`), or `{"test_time_adaptation": false, "smoke": true}`
     for 60s 8-GPU merge smokes (`README.md §2.4`).
  3. Explicit mutual-exclusion checks across competing single-axis candidates (`D5/D5b`, `O1/O1b`, `K5/K5b`).
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(HERE, "base_fast")
OPT_KERNELS_DIR = os.path.join(HERE, "opt_kernels")
STOCK_V1_DIR = "/opt/start/mainline/v1_130m"

COMPONENT_FLAGS: dict[str, list[str]] = {
    # Group A — Data & Tokenizer
    "D1": ["--d1_res1", "1"],
    "D9": ["--stage12_hygiene", "1"],
    "D4_wincopy": ["--win_copy_fix", "1"],
    "D4_wincats": ["--d4_wincats", "1"],
    "D5": ["--crop_warm_div", "8", "--crop_warm_args_only", "1"],
    "D5b": ["--crop_warm_div", "12", "--crop_warm_args_only", "0"],
    "doc_pack": ["--doc_pack", "1"],
    "snake_qfix": ["--snake_qfix", "1"],
    "D8": ["--d8_sysmacro", "1"],
    "homoconj_bpe": ["--homoconj_bpe", "1"],
    "smem_49k": ["--smem_49k", "1"],
    "lex_idcore": ["--lex_idcore", "1"],
    "lex_punct": ["--lex_punct", "1"],
    "dirpmi_d4": ["--dirpmi_frac", "0.25"],
    "forge_rare": ["--forge_rare", "1"],
    "forge_rareid": ["--forge_rare", "1"],
    "piecetau": ["--fold_piece_tau", "1"],
    # Group B — Optimizer, Schedule & Averaging
    "O2": ["--o2_late_cal", "1"],
    "emb_slice_adamh": ["--emb_slice_adamh", "1"],
    "head_row_eq": ["--head_row_eq", "0.50"],
    "O4": ["--lr_mult", "0.72"],
    "O5": ["--wsd_shape", "1msqrt"],
    "wsd_decay045": ["--wsd_decay", "0.45"],
    "wsd_045": ["--wsd_decay", "0.45"],
    "O1": ["--avg_kind", "swa_sph05"],
    "O1b": ["--avg_kind", "ema_slow_sph075"],
    # Knockouts & Dose Follow-ups
    "K1": ["--use_mtp", "0"],
    "K2": ["--beta_conj_peak", "0.0"],
    "K3": ["--use_dual_surface", "0"],
    "K4a": ["--use_smear", "0"],
    "K4b": ["--sublayer_scale", "0"],
    "K4c": ["--attn_res_stride", "6"],
    "K5": ["--head_drop_peak", "0.0"],
    "K5b": ["--head_drop_peak", "0.06"],
    "K6": ["--flat_ce", "1"],
    # Group D — Exact-Math Speedup Swaps & Fallbacks (`G1+G2b+G3+G4` live in `base_fast/`)
    "G2": [],
    "G5": [],
    "G6": [],
    "G7": [],
    "no_G1": [],
    "no_G4": [],
}

CONFLICT_GROUPS: tuple[set[str], ...] = (
    {"D5", "D5b"},
    {"O1", "O1b"},
    {"K5", "K5b"},
)

FLOAT_KEYS = {
    "beta_conj_peak",
    "head_drop_peak",
    "head_row_eq",
    "lr_mult",
    "wsd_decay",
    "dirpmi_frac",
}
STR_KEYS = {"variant_name", "avg_kind", "wsd_shape"}


def build_variant_dir(
    dst_dir: str,
    variant_name: str,
    components: list[str],
    seed: int = 0,
    smoke: bool = False,
    seconds: int | None = None,
) -> None:
    comp_set = set(components)
    for grp in CONFLICT_GROUPS:
        both = sorted(comp_set & grp)
        if len(both) > 1:
            raise ValueError(f"Mutually exclusive components requested together: {both}")
    for comp in components:
        if comp not in COMPONENT_FLAGS:
            raise ValueError(f"Unknown component {comp!r}; known: {sorted(COMPONENT_FLAGS)}")

    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(BASE_DIR, dst_dir)

    if "G2" in comp_set:
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "g2_model.py"), os.path.join(dst_dir, "model.py"))
        shutil.copy2(
            os.path.join(OPT_KERNELS_DIR, "g2_inkling_static_sconv.py"),
            os.path.join(dst_dir, "inkling_static_sconv.py"),
        )
    if "G5" in comp_set:
        shutil.copy2(
            os.path.join(OPT_KERNELS_DIR, "g5_inkling_attnres_v2.py"),
            os.path.join(dst_dir, "inkling_attnres_v2.py"),
        )
    if "G6" in comp_set:
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "g6_optim_zero1.py"), os.path.join(dst_dir, "optim_zero1.py"))
    if "G7" in comp_set:
        shutil.copy2(
            os.path.join(OPT_KERNELS_DIR, "inkling_step_fused.py"),
            os.path.join(dst_dir, "inkling_step_fused.py"),
        )
    if "no_G1" in comp_set:
        shutil.copy2(os.path.join(STOCK_V1_DIR, "inkling_attn_fused.py"), os.path.join(dst_dir, "inkling_attn_fused.py"))
        for extra_gl in ("sr72_attn_gl.py", "sr72_attn_gl2.py"):
            p_gl = os.path.join(dst_dir, extra_gl)
            if os.path.exists(p_gl):
                os.unlink(p_gl)
    if "no_G4" in comp_set:
        shutil.copy2(os.path.join(STOCK_V1_DIR, "inkling_sconv.py"), os.path.join(dst_dir, "inkling_sconv.py"))

    extra_args = ["--variant_name", variant_name]
    for comp in components:
        extra_args.extend(COMPONENT_FLAGS[comp])

    seed_int = int(seed)
    overrides: dict[str, object] = {"variant_name": variant_name, "seed": seed_int}
    i = 0
    while i < len(extra_args):
        k = extra_args[i].lstrip("-")
        v = extra_args[i + 1]
        if k in STR_KEYS:
            overrides[k] = str(v)
        elif k in FLOAT_KEYS:
            overrides[k] = float(v)
        else:
            overrides[k] = int(v)
        i += 2

    if smoke:
        budget_obj: dict[str, object] = {"test_time_adaptation": False, "smoke": True}
    elif seconds is None:
        budget_obj = {"test_time_adaptation": False}
    else:
        budget_obj = {"seconds": int(seconds), "test_time_adaptation": False}

    # IMPORTANT (`nanotb/judge.py:227` & `mainline/README.md §2.3`):
    # `nanotb.judge` always passes `--seed 0` explicitly on the command line in speedrun mode.
    # Therefore `_args.seed` MUST be assigned AFTER `ap.parse_args()` when `seed != 0`,
    # whereas model/data flags use `ap.set_defaults` so `preflight.py` CLI overrides still work.
    train_py_path = os.path.join(dst_dir, "train.py")
    with open(train_py_path, "r", encoding="utf-8") as f:
        src = f.read()
    needle = "    return ap.parse_args()\n"
    if needle not in src:
        raise RuntimeError("Could not locate `return ap.parse_args()` in train.py")
    post_seed_line = f"    _args.seed = {seed_int}\n" if seed_int != 0 else ""
    override_block = (
        "    _PRESET = " + repr(overrides) + "\n"
        "    for _k, _v in _PRESET.items():\n"
        "        ap.set_defaults(**{_k: _v})\n"
        "    _args = ap.parse_args()\n"
        + post_seed_line
        + "    return _args\n"
    )
    src = src.replace(needle, override_block, 1)
    with open(train_py_path, "w", encoding="utf-8") as f:
        f.write(src)

    with open(os.path.join(dst_dir, "budget.json"), "w", encoding="utf-8") as f:
        json.dump(budget_obj, f, indent=2)
        f.write("\n")

    g_list = [g for g, ok in (("G1", "no_G1" not in comp_set), ("G2b", True), ("G3", True), ("G4", "no_G4" not in comp_set)) if ok]
    for g_opt in ("G2", "G5", "G6", "G7"):
        if g_opt in comp_set:
            g_list.append(g_opt)
    g_stack = "+".join(g_list)
    readme = (
        f"# {variant_name}\n\n"
        f"- Base: `/opt/start/mainline/v1_130m` + Group D exact-math speedup stack (`{g_stack}`)\n"
        f"- Active components: `{components}`\n"
        f"- Seed: `{seed_int}` | Smoke: `{smoke}`\n"
    )
    with open(os.path.join(dst_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write(readme)


def pack_deterministic_tar_gz(src_dir: str, out_tar_gz: str) -> tuple[int, str]:
    entries = []
    for root, dirs, files in os.walk(src_dir):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__" and not d.startswith("."))
        for fn in sorted(files):
            if fn.endswith((".pyc", ".pyo")) or fn.startswith("."):
                continue
            full = os.path.join(root, fn)
            rel = os.path.relpath(full, src_dir)
            entries.append((rel, full))
    entries.sort(key=lambda x: x[0])

    with open(out_tar_gz, "wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz_f:
            with tarfile.open(mode="w", fileobj=gz_f, format=tarfile.PAX_FORMAT) as tf:
                for rel, full in entries:
                    with open(full, "rb") as rf:
                        data = rf.read()
                    ti = tarfile.TarInfo(name=rel)
                    ti.size = len(data)
                    ti.mtime = 0
                    ti.uid = 0
                    ti.gid = 0
                    ti.uname = ""
                    ti.gname = ""
                    ti.mode = 0o755 if os.access(full, os.X_OK) else 0o644
                    tf.addfile(ti, io.BytesIO(data))

    sz = os.path.getsize(out_tar_gz)
    h = hashlib.sha256()
    with open(out_tar_gz, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return sz, h.hexdigest()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        test_s0 = os.path.join(HERE, "selftest_superset_s0")
        test_s1 = os.path.join(HERE, "selftest_superset_s1")
        comps = [
            "D1", "D9", "D8", "D5", "doc_pack", "snake_qfix", "homoconj_bpe",
            "smem_49k", "lex_idcore", "lex_punct", "dirpmi_d4", "forge_rare", "piecetau",
            "O1b", "O2", "emb_slice_adamh", "head_row_eq", "O4", "wsd_decay045",
            "K1", "K4b", "K5b", "G2", "G5", "G6", "G7",
        ]
        build_variant_dir(test_s0, "v2_130m_selftest_s0", comps, seed=0, smoke=False)
        build_variant_dir(test_s1, "v2_130m_selftest_s1", comps, seed=1, smoke=False)
        sz0, sha0 = pack_deterministic_tar_gz(test_s0, test_s0 + ".tar.gz")
        sz1, sha1 = pack_deterministic_tar_gz(test_s1, test_s1 + ".tar.gz")
        print(f"SELFTEST s0 OK: {sz0} B sha256={sha0}")
        print(f"SELFTEST s1 OK: {sz1} B sha256={sha1}")
