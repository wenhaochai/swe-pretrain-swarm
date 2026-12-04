# `[V2][130m]` `D4` (`#8168047`) — Window-Local Orphan-Copy Promotion (`cat 7 -> 6`, Forward `cat 8` Preserved)

- **Catalog ID (`CANDIDATES.md`)**: **`D4`** (`#8168047`, `sr-26`; paired with `sr-45` `#dacab75` testing `cat 7 -> 6` + `cat 8 -> 0/3`).
- **Base trunk**: `/opt/start/mainline/v1_130m` (`10/11` non-`data_prep.py` `.py` files `100%` SHA-256 identical on `seed 0`; `seed 1` adds only `args.seed = 1` right after `args = parse()` in `train.py` per `/opt/start/mainline/README.md §2.3`).
- **Single-factor change (`data_prep.py`, `FracInklingStream.window`)**:
  - When a `T = 32,768` window slices the opening session at a positive left-crop offset (`a > 0`, `dst0 == 0`), `_retag_left_cropped_c7` upgrades session-level `cat == 7` (`args_copy`, `w = 0.96`) tokens to `cat == 6` (`args_synth`, `w = 1.24`) whenever their canonical 2-gram antecedent (`(canon_lut[t_{p-1}], canon_lut[t_p])`) fell strictly outside the window (`first_q >= p - 1`), while keeping `100%` of forward `cat == 8` copy-source supervision (`w = 0.42`, `HomoConj` active) intact.
  - Zero change to token IDs, session permutation, `CopyTikTok` (`V = 32,768`), `a_mask_m`, `conj_m`, `TF-MTP-{2,3}` index sampling, RNG draws, disk/RAM footprint, or GPU `ms/step` (`12,034` steps / `6,309,281,792` tokens on `seed 0`; `11,987` steps / `6,284,640,256` tokens on `seed 1`).
