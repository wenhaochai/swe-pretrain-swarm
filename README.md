# `sr-68/data-v2-c9-ultramerge` — Group C Data + Tokenizer Track Ultramerge on Frozen `/opt/start/data_ref` v2

## Frozen Architecture & Optimizer Invariant (`11/11` SHA-256 Identical)
All 11 non-data `.py` files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are byte-for-byte SHA-256 identical to `/opt/start/data_ref` v2 (`12L x 1024D`, single-pass `Inkling 2 Mini`, `228.22M` params). Only `train.py` and `extra_stream.py` are modified.

## Paired Evidence & Orthogonal Group C Synthesis (`INKLING.md` Refresh 8 + `#209904c`)
Built on `C8` (`sr-24` `nanotb/545 = 0.202910` + `b07` base + `sr-68` `nanotb/550 = 0.211521` `/dev/shm` `K=8` Best-Fit `ExtraWindowStream`) plus Refresh 8 (`#209904c`) exact `M.bos_id = None` alignment:
1. **`--shifted_bos 0` + Exact `M.bos_id = None` Scorer Calibration (`INKLING.md` Refresh 8, `#209904c`)**: Frozen `model.py:1370` sets `M.bos_id = None`, so `nanotb/bpb.py` uses `L = 32768` (`T_w`, NOT `T_w - 1`) and `prepend = False` on every shifted `>32K` window (`--shifted_bos 0` beats `1` by `-2.54 mbpb` on `s1337`, `-1.24 mbpb` 2-seed mean), while stripping `retokenize_corpus_parallel`'s trailing `eos_id` across `4` windows/doc (`probe_max_wins = 8`).
2. **`wide75 = (0.75, 0.50, 0.16, 0.22)` Across `15m`, `1h`, and `6h` (`--horizon_wide64 0`)**: Verified across `5/5` seeds (`sr-19` `-0.00741`, `sr-08` `-0.00755`) on `ISO_HOMO_COPY_BPE_PAT` (`min_freq=2`), keeping `res0_rel = 0.16` (`#865dc39`).
3. **Overlapped `AsyncTokenizerFitter` (`--_fit_tok_worker`, `CUDA_VISIBLE_DEVICES=""`) During Early GPU Preflight**: Bit-exact `custom_tok.json`, saving `~14.5s` (`+33` extra 32K steps).
4. **Full Spherical Pareto SWA/EMA Pool (`optim_zero1.py`: `swa`, `swa_sph`, `swa_sph07`, `swa_sph05`, `blend_swa_final`, `swa_late`, `swa_late_sph`, `ema_fast`, `ema_slow_sph`, `ema_slow_sph075`, `blend_swa_ema_sph`) + Bidirectional `--win_local_cats 2` + 4-Fold Unseen-Repo OOF-Gated `FoldedPieceTau-6`**.
5. **Bounded 6-Entry `epoch_cache` FIFO (`StageLoader`, `1h`/`6h` RAM-safe) + Post-Cycle `<tool_args>`-Positive SplitMix64 Window Jitter (`ep_i >= max(2, len(pool_c))`, `sr-28`) + `--post_reserve_s 25.0` (`+12` extra 32K steps)**.
