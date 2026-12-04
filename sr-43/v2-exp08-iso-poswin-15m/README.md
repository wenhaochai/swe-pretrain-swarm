# `sr-43/v2-exp08-iso-poswin-15m` — Group B Data Efficiency Synthesis on Frozen `data_ref` v2

All 11 non-data `.py` files (`cuda_kernels.py`, `eval_utils.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are 100% SHA-256 byte-identical to `/opt/start/data_ref` v2 (`12L x D=1024` single-pass Inkling 2 Mini, `228.2M` params). Only `train.py`, `extra_stream.py`, and `budget.json` (`900s` screen / `3600s` confirmation, `"test_time_adaptation": false`) are modified.

## Statistical & Systems Stack
1. **Restored `data_ref` v2 Tokenizer, Diversity Selection & Multi-Epoch Schedule**:
   - `ISO_HOMO_COPY_BPE_PAT` (`V=32,768`, `min_freq=2`, `SystemBodyMacro`) + wide `sr37` diversity selection (`0.75/0.50/0.16/0.22`) + multi-epoch auxiliary floor (`--stage1_end=0.12, --stage2_end=0.65, --anneal_start=0.60, --anneal_end=1.0, --anneal_lr_integral=0, --anneal_min=0.15, --anneal_min_dead=0.15, --anneal_min_src=-1.0` -> `0.50` floor).
2. **Eval-Aligned `ctx_warmup = T // 12 = 2730` + CopySafe `q/16` Prefix Ramp (`--copysafe_ramp=1`)**:
   - Matches `score.py` stride (`S = T // 2`) across both `StageLoader` and `ExtraWindowStream`, warming `SConv` + `sliding_window=1024` over `[0, T >> 4)` (`2048` at `32K`), ramping `cat != 7` across `[2048, 2730)` via 256-entry `q/16` LUTs while shielding `cat == 7`, and supervising `[2730, T)` at 100% calibration.
3. **Purified 3-Gram/`>=14B` `cat-8` (`--purified_cat8=1`) + Window-Local `(6, 7, 8)` Recalibration (`--win_local_cats=1`) + Uniform `<tool_args>`-Positive Window Filtering (`--pos_win_filter=1`)**:
   - Cuts false-positive `cat-8` `copy_src` tags by `72.7%` (`516,819 -> 140,907`) and beat `B2_win_recal` on `2/2` CRN seeds (`-0.01246` `<tool_args>` BPB, `-0.01356` `<tool_call>` BPB, `0` `/data/dev` reads).
4. **Zero-Stall Startup, Step Throughput & Exact Wall-Clock Calibration**:
   - Overlaps `AsyncTokenizerFitter` (`RAYON_NUM_THREADS=32`) + `AsyncMetadataScanner` + `auto_discover_subsets` concurrently behind `_run_early_gpu_preflight` (`~77s`), reclaiming `~16s` (`+40–45` extra `32K x 8` steps).
   - Non-skipping primary `StageLoader` cursor (`--nonskip_extra=1`), rank-synchronized `should_use_extra(batch_seq * bl + j)` over `/dev/shm` `K=8` Best-Fit `ExtraWindowStream`, `<eos>` `pad_stride=64` tail padding, collapsed `(32768, 8)` Stage 2->3 transition, 5-candidate Pareto SWA/EMA sweep (`--holdout_docs=80, --gap_probe_docs=32`), and `[clock_post_warm]` budget calibration (`score_reserve_s=65.0, post_reserve_s=32.0`).
