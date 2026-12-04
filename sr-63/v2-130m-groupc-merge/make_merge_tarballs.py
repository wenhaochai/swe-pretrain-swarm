#!/usr/bin/env python3
"""
Deterministic builder for Group C [V2][130m] MERGE, 60s 8-GPU smoke, and coupled LOO tarballs.
Extends `sr-68/v2-130m-merge-kit/base_fast/` with:
  1. Post-`parse_args()` `args.seed = int(seed)` assignment (`README.md §2.3`), preventing
     `nanotb.judge`'s explicit `--seed 0` CLI argument (`judge.py:227`) from overwriting `seed = 1`.
  2. Full 23-component coverage across Group A/B/C/D (`D9, D8, D4_wincopy, D4_wincats, D5, D5b,
     doc_pack, O1, O1b, O2, ls_nonargs, lex_idcore, forge_rareid, G2, G5, K1..K6`).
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
OPT_G5_PATH = os.path.join(HERE, "opt_g5_inkling_attnres_v2.py")

COMPONENT_FLAGS = {
    "D9": ["--stage12_hygiene", "1"],
    "D8": ["--sysmacro_16", "1"],
    "D4_wincopy": ["--win_copy_fix", "1"],
    "D4_wincats": ["--d4_wincats", "1"],
    "D5": ["--crop_warm_div", "8"],
    "D5b": ["--crop_warm_div", "12"],
    "doc_pack": ["--doc_pack", "1"],
    "O2": ["--o2_late_cal", "1"],
    "O4": ["--lr_mult", "0.72"],
    "O1": ["--avg_kind", "swa_sph05"],
    "O1b": ["--avg_kind", "ema_slow_sph075"],
    "piecetau": ["--folded_piece_tau", "1"],
    "ls_nonargs": ["--ls_nonargs", "0.10"],
    "lex_idcore": ["--lex_idcore", "1"],
    "forge_rareid": ["--forge_rareid", "1"],
    "G2": ["--g2_epilogue", "1"],
    "G5": [],  # swaps `inkling_attnres_v2.py` with `opt_g5_inkling_attnres_v2.py`
    "K1": ["--use_mtp", "0"],
    "K2": ["--beta_conj_peak", "0.0"],
    "K3": ["--use_dual_surface", "0"],
    "K4a": ["--use_smear", "0"],
    "K4b": ["--sublayer_scale", "0"],
    "K4c": ["--attn_res_stride", "6"],
    "K5": ["--head_drop_peak", "0.0"],
    "K6": ["--flat_ce", "1"],
}

FLOAT_KEYS = {"beta_conj_peak", "head_drop_peak", "ls_nonargs", "lr_mult"}
STR_KEYS = {"variant_name", "avg_kind"}


def build_variant_dir(
    dst_dir: str,
    variant_name: str,
    components: list[str],
    seed: int = 0,
    smoke: bool = False,
    seconds: int = 5400,
) -> None:
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(BASE_DIR, dst_dir)

    extra_args = ["--variant_name", variant_name]
    use_g5 = False
    for comp in components:
        if comp not in COMPONENT_FLAGS:
            raise ValueError(f"Unknown component {comp!r}; known: {sorted(COMPONENT_FLAGS)}")
        if comp == "G5":
            use_g5 = True
        else:
            extra_args.extend(COMPONENT_FLAGS[comp])

    if use_g5:
        if not os.path.isfile(OPT_G5_PATH):
            raise FileNotFoundError(f"Missing {OPT_G5_PATH} for G5 swap")
        shutil.copy2(OPT_G5_PATH, os.path.join(dst_dir, "inkling_attnres_v2.py"))

    train_py_path = os.path.join(dst_dir, "train.py")
    with open(train_py_path, "r", encoding="utf-8") as f:
        src = f.read()

    overrides: dict[str, object] = {"variant_name": variant_name}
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
        budget_obj = {"test_time_adaptation": False, "smoke": True}
    else:
        budget_obj = {"seconds": int(seconds), "test_time_adaptation": False}

    # IMPORTANT (`nanotb/judge.py:227` & `mainline/README.md §2.3`):
    # `nanotb.judge` always passes `--seed 0` explicitly on the command line in speedrun mode.
    # Therefore `seed` MUST be assigned on `args` AFTER `ap.parse_args()` when `seed != 0`,
    # whereas model/data flags use `ap.set_defaults` so `preflight.py` CLI overrides still work.
    needle = "    return ap.parse_args()\n"
    if needle not in src:
        raise RuntimeError("Could not locate `return ap.parse_args()` in train.py")
    seed_int = int(seed)
    seed_post = f"    args.seed = {seed_int}\n" if seed_int != 0 else ""
    override_block = (
        "    _PRESET = " + repr(overrides) + "\n"
        "    for _k, _v in _PRESET.items():\n"
        "        ap.set_defaults(**{_k: _v})\n"
        "    args = ap.parse_args()\n"
        + seed_post +
        "    return args\n"
    )
    src = src.replace(needle, override_block, 1)
    with open(train_py_path, "w", encoding="utf-8") as f:
        f.write(src)

    with open(os.path.join(dst_dir, "budget.json"), "w", encoding="utf-8") as f:
        json.dump(budget_obj, f, indent=2)
        f.write("\n")

    g_stack = "G1+G2b+G3+G4" + ("+G2" if "G2" in components else "") + ("+G5" if use_g5 else "")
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
            "D9", "D8", "D4_wincats", "D5", "doc_pack",
            "O1", "O2", "O4", "piecetau", "lex_idcore", "forge_rareid",
            "K4b", "G2", "G5",
        ]
        build_variant_dir(test_s0, "v2_130m_selftest_s0", comps, seed=0, smoke=False, seconds=5400)
        build_variant_dir(test_s1, "v2_130m_selftest_s1", comps, seed=1, smoke=False, seconds=5400)
        sz0, sha0 = pack_deterministic_tar_gz(test_s0, test_s0 + ".tar.gz")
        sz1, sha1 = pack_deterministic_tar_gz(test_s1, test_s1 + ".tar.gz")
        print(f"SELFTEST s0 OK: {sz0} B sha256={sha0}")
        print(f"SELFTEST s1 OK: {sz1} B sha256={sha1}")
