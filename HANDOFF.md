# HANDOFF — sr-27 `exp17o_v2_punctlex_propqmc_6h` (`seconds=21600`, `test_time_adaptation=false`)

- **Hypothesis**: Combines `exp17n` (`cw = T//12 = 2730` with `warm_args_only = 0`, full-window `win_copy_fix = 1`, `wide75` `0.75/0.50/0.16/0.22`, 8-rank overlapped `--_cpu_prep_worker` + `5.9s` `pyarrow` metadata scan, `holdout_docs = 48` singleton repos, fused `want_tcal=True` 10-candidate Hyperball SWA/EMA + 95-pt `1/tau*`) with three zero-overhead (`0.00 ms/step`, `0 B` extra HBM, `0.000s` inference cost) Group-B fixes:
  1. **`_punctlex_surface_rows` (`L4_stem_spunct25`, `#542ba2b`, `-20.76 mbpb` CRN)**: rescues `+6,422` delimiter-glued `CopyTikTok` identifier stems (`22,115 -> 28,537`, `67.5% -> 87.1%` shared vocab, `0` missed multi/trailing-delim stems) with exact `P^2 == P` idempotence and `0.0e+00` fold equivalence (`0` edits to `lexical.py`).
  2. **`PropArgsQMC` (`#5425c6c`, `-0.14852` bpt `3/3`-seed CRN)**: `O(1)` 64-tok block-prefix `_ArgsSpanIndex.count_args` + `min(count_args, T//8)^1.0` Weyl QMC window selection across both primary (`train.py`) and `/data/train/extra` (`extra_stream.py`).
  3. **`val_doc_ids` `res==1`-first shuffled order fix (`sr-24/b09`)**: preserves shuffled `res==1`-first order instead of sorting by document index.
- **Architecture & Frozen Files**: `11/11` non-data `.py` files are **100% SHA-256 identical** to `/opt/start/data_ref` (`Rule 1` & `Rule 2`).
- **Expected Result**: `< 0.130` Dev `AgenticBPB` at `1h` (`~7,905` steps in `~3,568s <= 3,600s`, `over_budget=False`) and `< 0.095` at `6h`.
- **Next Step**: Confirm at `1h`, then run `[V2][130m]` candidate `O1` (`seed 0` & `seed 1`, `< 0.151205` bar) and `exp17o` `6h` scale-up.
