#!/usr/bin/env python3
"""
Deterministic builder for Group C [V2][130m] MERGE, 60s 8-GPU smoke, and coupled LOO tarballs.
Uses `/workspace/v2_130m_merge_kit/base_fast/` as the immutable modular template and writes
variant directories with customized `budget.json` (`--seed`, `--variant_name`, and active flags)
plus `README.md`, then packs reproducible `.tar.gz` archives (`mtime=0`, `uid=0`, `gid=0`).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sys
import tarfile

BASE_DIR = "/workspace/v2_130m_merge_kit/base_fast"
OPT_KERNELS_DIR = "/workspace/v2_130m_merge_kit/opt_kernels"
STOCK_V1_DIR = "/opt/start/mainline/v1_130m"

# Component -> CLI flag mapping (each accepted [V2][130m] winner is a clean orthogonal flag)
COMPONENT_FLAGS = {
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
    "piecetau": ["--fold_piece_tau", "1"],
    "O2": ["--o2_late_cal", "1"],
    "emb_slice_adamh": ["--emb_slice_adamh", "1"],
    "O_hre050": ["--head_row_eq", "0.50"],
    "O4": ["--lr_mult", "0.72"],
    "O5": ["--wsd_shape", "1msqrt"],
    "wsd_decay045": ["--wsd_decay", "0.45"],
    "O1": ["--avg_kind", "swa_sph05"],
    "O1b": ["--avg_kind", "ema_slow_sph075"],
    "K1": ["--use_mtp", "0"],
    "K2": ["--beta_conj_peak", "0.0"],
    "K3": ["--use_dual_surface", "0"],
    "K4a": ["--use_smear", "0"],
    "K4b": ["--sublayer_scale", "0"],
    "K4c": ["--attn_res_stride", "6"],
    "K5": ["--head_drop_peak", "0.0"],
    "K5b": ["--head_drop_peak", "0.06"],
    "K6": ["--flat_ce", "1"],
    # Group D single-file kernel swaps / fallbacks
    "G2": [],
    "G5": [],
    "G6": [],
    "G7": [],
    "no_G1": [],
    "no_G4": [],
}


def build_variant_dir(
    dst_dir: str,
    variant_name: str,
    components: list[str],
    seed: int = 0,
    smoke: bool = False,
    seconds: int = 7200,
) -> None:
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(BASE_DIR, dst_dir)

    if "G2" in components:
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "g2_model.py"), os.path.join(dst_dir, "model.py"))
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "g2_inkling_static_sconv.py"), os.path.join(dst_dir, "inkling_static_sconv.py"))
    if "G5" in components:
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "g5_inkling_attnres_v2.py"), os.path.join(dst_dir, "inkling_attnres_v2.py"))
    if "G6" in components:
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "g6_optim_zero1.py"), os.path.join(dst_dir, "optim_zero1.py"))
    if "G7" in components:
        shutil.copy2(os.path.join(OPT_KERNELS_DIR, "inkling_step_fused.py"), os.path.join(dst_dir, "inkling_step_fused.py"))
    if "no_G1" in components:
        shutil.copy2(os.path.join(STOCK_V1_DIR, "inkling_attn_fused.py"), os.path.join(dst_dir, "inkling_attn_fused.py"))
        for extra_gl in ("sr72_attn_gl.py", "sr72_attn_gl2.py"):
            p_gl = os.path.join(dst_dir, extra_gl)
            if os.path.exists(p_gl):
                os.unlink(p_gl)
    if "no_G4" in components:
        shutil.copy2(os.path.join(STOCK_V1_DIR, "inkling_sconv.py"), os.path.join(dst_dir, "inkling_sconv.py"))

    extra_args = ["--variant_name", variant_name]
    for comp in components:
        if comp not in COMPONENT_FLAGS:
            raise ValueError(f"Unknown component {comp!r}; known: {sorted(COMPONENT_FLAGS)}")
        extra_args.extend(COMPONENT_FLAGS[comp])
    if int(seed) != 0:
        extra_args.extend(["--seed", str(int(seed))])

    # Embed defaults directly into `train.py` argparse so `nanotb` harness (which invokes `python3 train.py --data ... --out ...`)
    # activates the exact requested variant + seed without relying on non-standard budget.json fields!
    train_py_path = os.path.join(dst_dir, "train.py")
    with open(train_py_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Override defaults cleanly via a single deterministic `_MERGE_OVERRIDES` dict applied right after `ap.parse_args()`
    overrides = {"variant_name": variant_name, "seed": int(seed)}
    i = 0
    while i < len(extra_args):
        k = extra_args[i].lstrip("-")
        v = extra_args[i + 1]
        if k in ("variant_name", "avg_kind", "wsd_shape"):
            overrides[k] = str(v)
        elif k in ("beta_conj_peak", "head_drop_peak", "lr_mult", "wsd_decay", "dirpmi_frac", "head_row_eq"):
            overrides[k] = float(v)
        else:
            overrides[k] = int(v)
        i += 2

    if smoke:
        # 60s 8-GPU smoke (`README.md §2.4`) uses `seconds` omitted + `smoke: true`
        budget_obj = {"test_time_adaptation": False, "smoke": True}
    else:
        budget_obj = {"seconds": int(seconds), "test_time_adaptation": False}

    # Apply component defaults via `ap.set_defaults` (so `preflight.py` CLI overrides like `--seq_len 512` still win),
    # AND force `_args.seed` post-parse whenever `seed != 0` because live `sandboxctl call train` explicitly passes
    # `--seed 0` on `sys.argv`!
    needle = "    return ap.parse_args()\n"
    if needle not in src:
        raise RuntimeError("Could not locate `return ap.parse_args()` in train.py")
    post_seed_line = f"    _args.seed = {int(seed)}\n" if int(seed) != 0 else ""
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

    readme = (
        f"# {variant_name}\n\n"
        f"- Base: `/opt/start/mainline/v1_130m` + Group D exact-math speedup stack (`G1+G2b+G3+G4`)\n"
        f"- Active components: `{components}`\n"
        f"- Seed: `{seed}` | Smoke: `{smoke}`\n"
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
        import gzip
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


def stage_for_git_collector(src_dir: str, forum_subdir: str, tar_sha256: str, notes: str) -> None:
    """Mirror exact submission files into `/workspace/forum/sr-68/<forum_subdir>/` + `attempt.json` (no `__pycache__`)."""
    dst = os.path.join("/workspace/forum/sr-68", forum_subdir)
    if os.path.exists(dst):
        shutil.rmtree(dst)
    shutil.copytree(src_dir, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"))
    with open(os.path.join(dst, "attempt.json"), "w", encoding="utf-8") as f:
        json.dump({"submission_sha256": str(tar_sha256), "notes": str(notes)}, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    # Smoke-test building a multi-axis sample variant if invoked with `--selftest`
    if "--selftest" in sys.argv:
        test_dir = "/workspace/v2_130m_merge_kit/selftest_all_axes"
        test_tar = "/workspace/v2_130m_merge_kit/selftest_all_axes.tar.gz"
        build_variant_dir(
            test_dir,
            variant_name="v2_130m_selftest_all_axes",
            components=[
                "D1", "D9", "D4_wincats", "D5b", "doc_pack", "snake_qfix", "D8", "homoconj_bpe", "smem_49k",
                "lex_idcore", "lex_punct", "dirpmi_d4", "forge_rare", "piecetau",
                "O1b", "O2", "emb_slice_adamh", "O_hre050", "O4", "O5", "wsd_decay045", "K5b",
                "G2", "G5", "G6", "G7",
            ],
            seed=0,
            smoke=False,
            seconds=7200,
        )
        sz, sha = pack_deterministic_tar_gz(test_dir, test_tar)
        print(f"SELFTEST OK: {test_tar} ({sz} bytes, sha256={sha})")
