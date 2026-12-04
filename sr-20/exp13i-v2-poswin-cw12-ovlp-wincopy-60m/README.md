# sr-20 exp13i (1h confirm): Frozen Inkling 2 Mini (`data_ref` v2, 11/11 `.py` SHA-256 identical) + `poswin` + `cw12` + Overlapped `AsyncTokenizerFitter` + Exact `LoadedModel.bos_id=None` (`shifted_bos=0`) + Window-Causal Copy Promotion (`win_copy_fix=1`)

Builds on `sr-24/data-v2-b06-15m@c46e0ed37` (`0.202910` `dev_bpb_tool_args`) and `sr-24/data-v2-b07-60m@76fcad87f`:

1. **100% Frozen Architecture & Optimizer (`11/11` non-data `.py` files SHA-256 byte-identical to `/opt/start/data_ref/`)**:
   - `12L x D=1024`, `loop_num_passes=1`, `SPLIT_FAR` `inkling_attn_fused`, `inkling_attnres_v2`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `DualSurface`, `SystemBodyMacro` + stock `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`), `ShardedInklingMuonH` + `Power-EMA` + `SWA` + `1/tau*`, horizon-adaptive selection (`wide64` `0.64/0.48/0.22/0.25` at 15m -> `wide75` `0.75/0.50/0.16/0.22` at 1h/6h, `uninvert_sampler=1`).
2. **Exact `LoadedModel.bos_id = None` / `nanotb/bpb.py:31,43` Shifted-Window Isomorphism (`--shifted_bos 0`)**:
   - Frozen `/opt/start/data_ref/model.py:1370` sets `LoadedModel.bos_id = None`, so `nanotb/bpb.py:31,43` evaluates shifted `>32K` windows raw (`L = 32768`, `prepend = False`). Restoring `--shifted_bos 0` eliminates the shifted-window `bos_id` mismatch (`-2.54 mbpb` CRN improvement on unseen-repo `nanotb.score`).
3. **Window-Causal Orphan-Copy Promotion (`--win_copy_fix 1`) Across `train.py` & `extra_stream.py` + L1 `pres2` Prefilter + 8-Epoch Cache Cap**:
   - Promotes orphan `cat == 7 -> 6` (`10 -> 9`) on cropped non-initial windows whose canonical 2-gram antecedent appeared only at `< a_lo` (cropped out of the `32K` window) across `StageLoader`, `ExtraWindowStream`, `_eval_static_val_bpb`, and `_fit_and_fold_val_temp`, upgrades `_WorkerTagger` to the 64KB L1 `pres2` prefilter, and bounds `StageLoader.epoch_cache` to `<= 8` entries for 6h+ scale-ups.
4. **Overlapped `AsyncTokenizerFitter` Subprocess Inside `_run_early_gpu_preflight` (`~24s` saved -> `~1,635` steps in `~3565s <= 3600s`)**.
