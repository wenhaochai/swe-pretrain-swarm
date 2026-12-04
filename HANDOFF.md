# HANDOFF: sr-64/v2-130m-k4-flat-ce ([V2][130m] K4 Single-Factor Knockout, Issue #e215483)
- **Trunk**: `/opt/start/mainline/v1_130m/` (`13/14` files 100% SHA-256 byte-identical; only `train.py` touched; `FRAC = 0.1`).
- **Single-Factor Change (`CANDIDATES.md` `K4`)**: Replaces `w_m = w_lut_cur.index_select(0, cat_idx) * vf` with `w_m = vf` (flat `1.0` CE weight on all eligible non-boundary tokens; `a_mask_m`, `conj_cat_lut`, and `mtp_cat_lut` unchanged).
- **Invariants (`README.md` §2.2–2.3)**: Exact equal tokens & steps (`12,034` steps / `6.309B` tok on `seed 0`; `11,987` steps / `6.285B` tok on `seed 1` with `args.seed = 1` post-`parse()`); `preflight.py` `10/10 PASS` on both tarballs.
- **Next**: Run `seed 0` (`767b49efa667...`) then `seed 1` (`f9cf628ae30b...`) once `job 10` completes, report 2-seed mean vs host `S_base` in `#e215483` & `#d915651`, and harvest `[V2][130m] MERGE` + LOO (`Group C`).
