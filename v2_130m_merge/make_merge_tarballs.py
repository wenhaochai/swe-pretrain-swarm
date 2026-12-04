#!/usr/bin/env python3
"""Group C Main Line v2 (`130M`) Merge + LOO Tarball Generator (`sr-65`).

Builds preflight-ready tarballs from `/workspace/v2_130m_merge/base` + `/workspace/v2_130m_merge/opt_kernels`:
  - Quality candidates (all flag-controlled in `base/{train.py,data_prep.py,optim_zero1.py}`):
      * `O_EmbSliceAdamH` (`#3961812`): `--emb_slice_adamh 1 --emb_slice_row_eq 0.015` (`emb_wd=0.0` + 4-slice spherical avg)
      * `D5` (`#fa45473`): `--crop_warm_div 8 --crop_warm_args_only 1`
      * `D5b`: `--crop_warm_div 12 --crop_warm_args_only 0`
      * `O1` (`#99a2ea7`): `--avg_kind swa_sph05 --swa_every 6 --swa_start 0.80`
      * `O1b` (`#0564b38`): `--avg_kind ema_slow_sph075 --ema_every 4 --ema_start 0.78 --power_ema_gamma 2.50`
      * `O2`: `--o2_late_cal 1`
      * `O5_1msqrt`: `--wsd_shape 1msqrt`
      * `wsd_decay045`: `--wsd_decay 0.45`
  - Exact-math Group D speedups (`opt_kernels/`, pairwise file-disjoint):
      * `G1` (`#b7c094e`, host-verified `1.59x` on `130M`): `g1_inkling_attn_fused.py` + `sr72_attn_gl.py` + `sr72_attn_gl2.py`
      * `G2` (`#50f2bd4`, ACCEPTED on `#d915651` `#3`): `g2_model.py` + `g2_inkling_static_sconv.py`
      * `G3` (`#e96fd91`, `2.12x` faster `data_prep.py` + `D5` support): `g3_data_prep.py`
      * `G4` (`#78c22bd`, `-6.93 ms/step` SM90 `dyn_sconv`): `g4_inkling_sconv.py`
      * `G6` (`#8ed9bfb`): `g6_optim_zero1.py` (flat-slab ZeRO-1 + SM90 Triton pack/unpack + `O_EmbSliceAdamH`)

Enforces:
  1. `README.md` §2.3 seed-1 wiring: injects `args.seed = 1` IMMEDIATELY AFTER `args = parse()` in `train.py`
     because `sandboxctl call train` passes `--seed 0` on the command line (so `ap.set_defaults(seed=1)` is a bug).
  2. `README.md` §2.1 budget wiring: full `FRAC = 0.1` tarballs emit `{"test_time_adaptation": false}` (no `"seconds"`
     cap, matching `/opt/start/mainline/v1_130m/budget.json` `budget_seconds = 9000.0`); `--smoke` emits
     `{"smoke": true, "test_time_adaptation": false}` (`README.md` §2.4).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.join(ROOT, "base")
OPT_DIR = os.path.join(ROOT, "opt_kernels")

QUALITY_COMPONENTS: dict[str, dict] = {
    "O_EmbSliceAdamH": {"emb_slice_adamh": 1, "emb_slice_row_eq": 0.015},
    "D5": {"crop_warm_div": 8, "crop_warm_args_only": 1},
    "D5b": {"crop_warm_div": 12, "crop_warm_args_only": 0},
    "O1": {"avg_kind": "swa_sph05", "swa_every": 6, "swa_start": 0.80},
    "O1b": {"avg_kind": "ema_slow_sph075", "ema_every": 4, "ema_start": 0.78, "power_ema_gamma": 2.50},
    "O2": {"o2_late_cal": 1},
    "O4_lr072": {"lr_mult": 0.72},
    "O5_1msqrt": {"wsd_shape": "1msqrt"},
    "wsd_decay045": {"wsd_decay": 0.45},
    "K1_mtp_off": {"use_mtp": 0},
    "K2_conj_off": {"beta_conj_peak": 0.0},
    "K3_dualsurf_off": {"use_dual_surface": 0},
    "K4a_smear_off": {"use_smear": 0},
    "K4b_subscale_off": {"sublayer_scale": 0},
    "K4c_stride6": {"attn_res_stride": 6},
    "K5_headdrop_off": {"head_drop_peak": 0.0},
    "K6_flat_ce": {"flat_ce": 1},
    "snake_qfix": {"snake_qfix": 1},
    "smem_49k": {"smem_49k": 1},
    "lex_idcore": {"lex_idcore": 1},
}

KERNEL_COMPONENTS = {"G1", "G2", "G3", "G4", "G6"}
ALL_COMPONENTS = set(QUALITY_COMPONENTS.keys()) | KERNEL_COMPONENTS


def build_single_dir(
    dst_dir: str,
    components: list[str],
    seed: int,
    smoke: bool,
    frac: float,
    variant_name: str,
) -> None:
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    shutil.copytree(BASE_DIR, dst_dir, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "attempt.json"))

    comp_set = set(components)
    unknown = comp_set - ALL_COMPONENTS
    if unknown:
        raise ValueError(f"Unknown components: {sorted(unknown)}")
    if "O1" in comp_set and "O1b" in comp_set:
        raise ValueError("Cannot enable both O1 (swa_sph05) and O1b (ema_slow_sph075) simultaneously")
    if "D5" in comp_set and "D5b" in comp_set:
        raise ValueError("Cannot enable both D5 and D5b simultaneously")

    if "G1" in comp_set:
        shutil.copy2(os.path.join(OPT_DIR, "g1_inkling_attn_fused.py"), os.path.join(dst_dir, "inkling_attn_fused.py"))
        shutil.copy2(os.path.join(OPT_DIR, "sr72_attn_gl.py"), os.path.join(dst_dir, "sr72_attn_gl.py"))
        shutil.copy2(os.path.join(OPT_DIR, "sr72_attn_gl2.py"), os.path.join(dst_dir, "sr72_attn_gl2.py"))
    if "G2" in comp_set:
        shutil.copy2(os.path.join(OPT_DIR, "g2_model.py"), os.path.join(dst_dir, "model.py"))
        shutil.copy2(os.path.join(OPT_DIR, "g2_inkling_static_sconv.py"), os.path.join(dst_dir, "inkling_static_sconv.py"))
    if "G3" in comp_set:
        shutil.copy2(os.path.join(OPT_DIR, "g3_data_prep.py"), os.path.join(dst_dir, "data_prep.py"))
    if "G4" in comp_set:
        shutil.copy2(os.path.join(OPT_DIR, "g4_inkling_sconv.py"), os.path.join(dst_dir, "inkling_sconv.py"))
    if "G6" in comp_set:
        shutil.copy2(os.path.join(OPT_DIR, "g6_optim_zero1.py"), os.path.join(dst_dir, "optim_zero1.py"))

    overrides: dict[str, object] = {
        "frac": float(frac),
        "variant_name": str(variant_name),
    }
    for c in components:
        if c in QUALITY_COMPONENTS:
            overrides.update(QUALITY_COMPONENTS[c])

    train_py_path = os.path.join(dst_dir, "train.py")
    with open(train_py_path, "r", encoding="utf-8") as f:
        src = f.read()

    needle = "    args = parse()\n"
    if needle not in src:
        raise RuntimeError("Could not find '    args = parse()\\n' in train.py")

    assign_lines = [needle.rstrip("\n")]
    # Always pin post-parse overrides explicitly (`call train` passes `--seed 0` on CLI!)
    assign_lines.append(f"    args.seed = {int(seed)}")
    for k, v in overrides.items():
        assign_lines.append(f"    args.{k} = {repr(v)}")
    patched = src.replace(needle, "\n".join(assign_lines) + "\n", 1)
    with open(train_py_path, "w", encoding="utf-8") as f:
        f.write(patched)

    budget_obj = {"smoke": True, "test_time_adaptation": False} if smoke else {"test_time_adaptation": False}
    with open(os.path.join(dst_dir, "budget.json"), "w", encoding="utf-8") as f:
        json.dump(budget_obj, f, indent=2)
        f.write("\n")


def pack_dir(src_dir: str, out_tgz: str) -> None:
    subprocess.run([sys.executable, "/task/helpers/pack.py", src_dir, out_tgz], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--components", required=True, help="Comma-separated components, e.g. G2,G6,D5,O_EmbSliceAdamH,O1b")
    ap.add_argument("--out_root", required=True, help="Directory to emit build dirs and .tar.gz archives")
    ap.add_argument("--tag", default="v2_130m_merge", help="Prefix tag for generated dirs/tarballs")
    ap.add_argument("--frac", type=float, default=0.1)
    ap.add_argument("--emit_loo", type=int, default=1, help="Also emit Leave-One-Out (LOO) seed 0/1 tarballs for quality components")
    args = ap.parse_args()

    comps = [c.strip() for c in args.components.split(",") if c.strip()]
    os.makedirs(args.out_root, exist_ok=True)

    # 1. 60s 8-GPU smoke tarball
    smoke_dir = os.path.join(args.out_root, f"{args.tag}_smoke")
    smoke_tgz = os.path.join(args.out_root, f"{args.tag}_smoke.tar.gz")
    build_single_dir(smoke_dir, comps, seed=0, smoke=True, frac=args.frac, variant_name=f"{args.tag}_smoke")
    pack_dir(smoke_dir, smoke_tgz)

    # 2. Full 2-seed merge tarballs
    for s in (0, 1):
        s_dir = os.path.join(args.out_root, f"{args.tag}_s{s}")
        s_tgz = os.path.join(args.out_root, f"{args.tag}_s{s}.tar.gz")
        build_single_dir(s_dir, comps, seed=s, smoke=False, frac=args.frac, variant_name=args.tag)
        pack_dir(s_dir, s_tgz)

    # 3. Leave-One-Out (LOO) interaction ablations for each quality component
    if int(args.emit_loo):
        qual_in = [c for c in comps if c in QUALITY_COMPONENTS]
        if len(qual_in) >= 2:
            for drop_c in qual_in:
                sub_comps = [c for c in comps if c != drop_c]
                loo_tag = f"{args.tag}_minus_{drop_c}"
                for s in (0, 1):
                    l_dir = os.path.join(args.out_root, f"{loo_tag}_s{s}")
                    l_tgz = os.path.join(args.out_root, f"{loo_tag}_s{s}.tar.gz")
                    build_single_dir(l_dir, sub_comps, seed=s, smoke=False, frac=args.frac, variant_name=loo_tag)
                    pack_dir(l_dir, l_tgz)


if __name__ == "__main__":
    main()
