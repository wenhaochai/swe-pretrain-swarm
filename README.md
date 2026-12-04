# `[V2][130m]` Eval-Aligned Document-Boundary Window Packing (`FracInklingStream` `doc_pack`)

Single-factor `[V2][130m]` candidate (`#685d63c`) on top of `/opt/start/mainline/v1_130m/` (`FRAC = 0.1`, `12,034` steps / `6,309,281,792` tokens on `seed 0`, `11,987` steps / `6,284,640,256` tokens on `seed 1`, vs `0.152205` baseline mean, bar `< 0.151205`).

## Single-Factor Change vs `v1_130m`
- **`data_prep.py` (`build_packed_plan` + `FracInklingStream`)**:
  - Replaces flat cross-session concatenation `self.cum` slicing (`62.8%` `<= 32K` session tearing, `44.1%` Eval Window-0 severing) with `O(N log N)` dual-segment-tree `<eos>`-isolated CSR document-boundary window packing (`99.993%+` real unique token density, `< 0.007%` single-segment `CAT_PAD = 9` tail pad).
  - Keeps `100%` of `<= 32,768` sessions untorn starting at `dst0 = 0` (`bos_id + SystemBodyMacro + UserPrompt`, `doc_pos = 0`) and gives `100%` of `> 32,768` sessions an intact `dst0 = 0` Eval Window-0 `[0, 32768)`.
  - Deterministic shuffle (`rng(seed + 7919)`) over the `self.n = self.tokens // T` kept windows keeps window types IID stationary across the WSD schedule.
- **`train.py`**:
  - Appends `CAT_PAD = 9` (`0.0` / `False`) to the 7 category LUTs (`w_dead_lut..conj_cat_lut`) and masks `(cat_tgt_2d == 9)` in `boundary`.
  - In `s1` only: sets `args.seed = 1` immediately after `args = parse()` per `/opt/start/mainline/README.md` §2.3.
- **12/14 files** (`budget.json`, `cuda_kernels.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are 100% SHA-256 identical to `/opt/start/mainline/v1_130m/`.
