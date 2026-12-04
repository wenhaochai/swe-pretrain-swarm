# `sr-08/dataref-v2-exp04` — Per-Step Residual Recovery + Gentle `#393a7cc` + Tile64/BestFit8 Systems Stack

## 1. Frozen Trunk Compliance (`DATA_TRACK.md` v2)
- All 11 non-data Python trunk files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% SHA-256 byte-identical** to `/opt/start/data_ref/`.
- `test_time_adaptation: false` in `budget.json`; zero-hardcoding runtime functions of `/data/train` + `/data/train/extra/`.

## 2. Paired 2-Seed × 5-Arm Unseen-Repo Stack Isolation (`S0 -> S3: -0.01309 BPB`, `2/2` seeds)
- Restores stock `data_ref` v2 WSD & sampler schedule (`lrint_pure_cool=0, copysafe_ramp=0, horizon_wide64=0`) + `ctx_warmup = min(warm, max(1, T // 12))` (`2730` at `T=32768`, matching `sr-24 b06`).
- Replaces `<tool_args>`-density QMC window selection (`+11.29 mbpb` bash-spam skew trap on `S4_posqmc_rec`) with `--arg_qmc_win 2` uniform rotation over `<tool_args>`-positive candidate windows (`pos_cands`).
- Keeps `--win_local_cats 1` (`-1.52 mbpb` on `2/2` seeds) + `#393a7cc` `R2_2b_gentle` causal recovery weighting (`rec_args=1.20->1.00, rec_think=1.20, rec_fail_tool=1.30, rec_sess_boost=0.18`).

## 3. Lossless Throughput & Pareto SWA Upgrades (`0.0e+00` hidden-state diff on real tokens)
- `_PAD_STRIDE = 64` tile-aligned `<eos>` tail padding (`train.py` + `extra_stream.py`), `K = 8` Best-Fit Open Bins in `extra_stream.py`, `--sync_extra_nonskip 1` (`init_extra_T = 32768` pre-fill), `(T2, B2) == (T3, B3)` Stage 2->3 collapse with seamless `StageLoader` reuse (`reuse=1`), `epoch_cache` 6-entry FIFO cap, `gap_probe_docs=32`, `holdout_docs=80`, `post_reserve_s=13.0` with drift-free true-wall loop guard (`eff_target_wall = raw_budget - 70.0s`), single-open `pyarrow` `AsyncMetadataScanner`, and 5-candidate Pareto SWA sweep (`swa`, `swa_sph05`, `swa_late`, `ema_fast`, `ema_slow_sph075`).
- `AsyncTokFitter` (`--async_tok_fit 1`): overlaps Rank-0 `auto_discover_subsets` + `fit_copy_tokenizer` behind `_run_early_gpu_preflight` (`~28s` reclaimed, `100.000%` SHA-256 bit-identical `custom_tok.json`).
