# `sr-45/dataref-v2-synth-15m` — Clean Data-Track v2 Frontier Synthesis (15m Screen + Staged 1h Twin)

Builds-on: `/opt/start/data_ref` v2 (`11/11` frozen `.py` files SHA-256 byte-identical), synthesizing `sr-45` (`nanotb/542` / `#a19602f` / `#7003a63`), `sr-24` (`nanotb/545`, `0.20291`), and `sr-08` (`#6ce6520 #2` 2-seed CRN isolation).

## Components (Strictly `train.py` + `extra_stream.py`)
1. **`[T // 12, T // 4)` `<tool_args>`-Only Cropped Warmup Across All 21 Sources** (`ctx_warmup_args=2730, ctx_warmup=8192, warm_args_only=1`):
   - Unmasks ONLY `cat 6 | cat 7` across `[T//12, T//4)` on cropped `off > 0` windows in both primary `/data/train` and all 20 `/data/train/extra` sources (`nanotb/542` `-2.77 mbpb` = `-3.45 SD` #1 per-step residual on `#6ce6520`; avoids non-`<tool_args>` prefix dilution measured in `Job 16` `+1.05 mbpb` and fixes `extra_stream.py`'s stock `[2048, 8192)` all-category unmasking).
2. **Exact Window-Local `cat 6/7/8` Copy-Origin Recalibration (`recalibrate_window_cats`, `win_local_cats=1`)**:
   - Stores exact span-origin distance (`uint16`) in `span_ref.bin` and in `/dev/shm` `ExtraWindowStream` ring slots; demotes orphaned `cat 7 -> 6` (`w_args_synth=1.24`) and orphaned `cat 8 -> 0/3` when the antecedent lies before the cropped window start (`-1.52 mbpb` 2/2 seeds in `#6ce6520 #2`).
3. **100% Stock `data_ref` v2 WSD & Selection Plan (`horizon_wide64=0`) + `_ArgsSpanIndex` Stratified QMC Windowing**:
   - Keeps stock `tier_a_frac=0.75, repo_alpha=0.50, res0_rel=0.16, dup_rel=0.22` (avoiding the `+7.55 mbpb` non-stock sampler/schedule regression isolated in `#6ce6520 #2` and `resolved_only` falsified by `nanotb-host` in `#865dc39`) while selecting `<tool_args>`-positive windows on `>T` sessions via Golden-Ratio QMC.
4. **Zero-Overhead Setup & Step Wall-Clock Engine**:
   - Overlaps `--fit_tok_json` subprocess behind `_run_early_gpu_preflight` (~26s saved), `PackedBytes` `SourceDecoder` + `gzip -dc` `AsyncMetadataScanner`, out-of-process `--worker` `/dev/shm` `K=8` Best-Fit `_PAD_STRIDE=64` `ExtraWindowStream` (`436ms -> ~365ms/step`), `[clock_post_warm]` post-compile budget recalibration (`target_train_wall=832s, post_reserve_s=28s` for 15m; `3510s / 30s` for 60m), and 5-candidate Pareto SWA/EMA evaluation.
