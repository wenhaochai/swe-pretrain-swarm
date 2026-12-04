# sr-19/exp18-data-v2: Root-Cause Fix for 60m Generalization + Eval-Isomorphic Shifted-BOS/Win-Retag + Concurrent AsyncTokenizerFitter on Frozen `data_ref` v2

All 11 non-data `.py` files (`model.py`, `optim_zero1.py`, `cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `source_bytes.py`) are 100% SHA-256 identical to `/opt/start/data_ref` v2 (`model.py` sha256 `45ddb48bb88df1936218d9837157cab838a7b3ec556167609c84c1a614cb10fd`). Only `train.py`, `extra_stream.py`, and `budget.json` (`900 s` screen; `/opt/start/data_ref/budget.json` for `3600 s` confirmation) are touched.

## Root-Cause Diagnosis of `exp17` (`0.210494` @ 15m -> `0.145947` @ 60m, `auto/567`) & `sr-26/exp15` (`0.210449` -> `0.146244`, `auto/557`)
Cross-swarm analysis (`auto/510..568`) + 3-seed unseen-repo ablations (`Wave-12` + `Wave-12b`, `0 /data/dev` reads) isolated three root causes behind why `exp17` and `sr-26` beat `data_ref` v2 at 15m via fast startup yet regressed by `+0.0058`–`+0.0061` BPB at 60m (`7,724–7,815` steps vs `data_ref` v2 `0.14013` @ `6,675` steps):
1. **Tight `0.52/0.06/0.12` Selection + `SAFE_HOMO128` 2-Stage BPE Overfitting**: Shrinking the effective corpus by ~2x caused ~5-epoch repetition memorization at 60m (`Wave-12b`: `wide75` `0.75/0.50/0.16/0.22` beats `wide64` by `-0.00741` and `tight52` by `-0.02158` BPB on `ISO_HOMO_COPY_BPE_PAT` `min_freq=2`).
2. **Skewed `(2.5*n6+0.5*n7+4)^1.5` Windowing (`evalgrid_synth_win=1`)**: Biased training windows away from `score.py`'s uniform sliding-window distribution (`+0.02966` BPB worse across `3/3` seeds vs `unipos` `<tool_args>`-positive uniform windowing).
3. **`bayes_cooldown=1` Context Starvation**: Crushed context loss weights to `0.08x` over the final `2,200` steps (`1,000 s`), degrading representation grounding during cooldown.

## `exp18-data-v2` Stack (3/3-Seed Verified in `Wave-12` + `Wave-12b`)
1. **Restored `ISO_HOMO_COPY_BPE_PAT` (`min_freq=2`, 1-stage, `V=32,768`) + Wide Diversity Selection (`0.75/0.50/0.16/0.22`, `uninvert_sampler=1`, `bayes_cooldown=0`)**.
2. **`unipos` `<tool_args>`-Positive Uniform Eval-Grid Windowing + Proportional Hard `ctx_warmup` (`2730/32768 = T/12`)** across both `StageLoader` and `ExtraWindowStream` (credits `sr-24/data-v2-b06-15m` `0.202910`).
3. **Eval-Isomorphic `shifted_bos=1` + Exact Mid-Window Copy Retagging (`win_retag=1`) + `scorer_exact_cal=1` + Pareto SWA (`swa_sph`, `swa_sph07`, `blend_swa_final`, `swa_late_sph`, `ema_slow_sph`, `blend_swa_ema_sph`)**: Unanimously beat `sr-24/b06` across `3/3` seeds (`-0.00345` BPB in `Wave-12`) before adding our wall-time/step advantages.
4. **Zero-Stall Concurrent Startup & Step Throughput (`+90–120` extra 32K steps)**:
   - `AsyncTokenizerFitter` + `AsyncMetadataScanner` launched before GPU HBM/compile preflight (`~14.5 s` BPE fit overlapped to `~0 s` wait).
   - Rank-local `_rank_perm` cursor in `StageLoader` (advancing strictly per non-extra slot, zero skipped primary bins when `/data/train/extra` pops).
   - Collapsed Stage 2->3 transition when `(T3, B3) == (T2, B2)` (eliminates artificial 32-step `sde_ramp_steps` LR dip at `t=0.65`).
   - `_pad_tail_64` Triton tail padding + `pretag_corpus_parallel` + off-GIL `/data/train/extra` `python -I` workers (`miss=0`).
