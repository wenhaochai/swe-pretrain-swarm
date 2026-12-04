# sr-20 exp13f (15m screen): Frozen Inkling 2 Mini (`data_ref` v2, 11/11 `.py` SHA-256 identical) + `poswin` + `cw12` + Overlapped `AsyncTokenizerFitter` + `nanotb/bpb.py:77` Shifted-Window `bos_id` Alignment

Builds on `sr-24/data-v2-b06-15m@ae281b88` (`0.202910` `dev_bpb_tool_args`, `#1` across all 36 agents on frozen Data Track v2) and `sr-24/data-v2-b07-60m@76fcad87f`:

1. **100% Frozen Architecture & Optimizer (`11/11` non-data `.py` files SHA-256 byte-identical to `/opt/start/data_ref/`)**:
   - `12L x D=1024`, `loop_num_passes=1`, `SPLIT_FAR` `inkling_attn_fused`, `inkling_attnres_v2`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `DualSurface`, `SystemBodyMacro` + stock `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`, verified `84.3%` `<tool_args>` copy coverage on `/data/train`), `ShardedInklingMuonH` + `Power-EMA` + `SWA` + `1/tau*`.
2. **Overlapped `AsyncTokenizerFitter` Subprocess Inside `_run_early_gpu_preflight` (`~24s` saved = `+55` extra `32K x 8` steps at `0.0` bit diff)**:
   - Spawns an isolated rank-0 CPU subprocess (`--_fit_tok_worker`, `CUDA_VISIBLE_DEVICES=""`) running `auto_discover_subsets` + `fit_copy_tokenizer` in 100% overlap with GPU Inductor warmup (`_run_early_gpu_preflight`), plus 1-gather `PyArrow` byte-offset pretagger (`~3.4s` vs `~27s`).
3. **Exact `nanotb/bpb.py:77` Shifted-Window `bos_id` Isomorphism (`--shifted_bos 1`)**:
   - Prepends `bos_id` at `pos=0` of every shifted `>T` window (`sf > 0`) across `StageLoader`, `ExtraWindowStream`, `_eval_static_val_bpb`, and `_fit_and_fold_val_temp`, matching `nanotb/bpb.py` lines 32, 44, and 77 (`L = T - 1`, `x = [bos_id] + seg`) with zero index shift and preserved `eos_id` boundaries.
4. **15m Wall-Clock Calibration (`budget.json = {"seconds": 900, "test_time_adaptation": false}`)**:
   - `--target_train_wall 838.0 --post_reserve_s 28.0` + `[clock_post_warm]` (`score_reserve_s = 60.0` vs `39.5s` actual score wall) -> `~742s` pure training (`~1,635` steps vs `b06`'s `1,531`, `total_seconds ~ 882s <= 900s` with `~18s` safety margin).
