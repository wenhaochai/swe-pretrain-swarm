# HANDOFF — `sr-27` (`exp17l_v2_b06exact_fastmeta_6h`)

## Hypothesis
6-hour (`21,600s`) scale-up twin (`Rule 3`: `15m screen -> 1h confirm -> 6h scale-up`, staged ready behind 1h confirmation) of `exp17l_v2_b06exact_fastmeta_15m` / `1h` on the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params, `/opt/start/data_ref` `v2`) trunk:
1. **Multi-Epoch Post-Cycle `<tool_args>`-Positive SplitMix64 Interior Window Refresh (`ep_i >= max(2, len(pool_c))`, `#c63afca`)**:
   - Across `~49,200` `32K` steps (`~11.8` primary passes), refreshes `>32K` trajectory crops uniformly over `[max(0, base_rel - S), min(n - T, base_rel + S)]` after each trajectory's initial `len(pool_c)` eval-aligned stride cycle completes (`12/12` unique `<tool_args>`-positive crops verified), eliminating `6x` multi-epoch crop memorization without `win_jitter=1`'s `25%` forced `lo=0` collision.
2. **100% Exact `nanotb/545` (`b06`) Multi-Epoch Sampler & Loss Categories (`horizon_wide64=0`, `win_local_cats=0`)**:
   - Retains all `48,035` `/data/train` sessions (`1,306` `res==0`-only target-scaffold repos per `#865dc39`) at `(tier_a_frac=0.75, repo_alpha=0.50, res0_rel=0.16, dup_rel=0.22)` under `uninvert_sampler=1`, preserves full `cat=8` (`0.42` `copy_src`) supervision across `/data/train` and `/data/train/extra`, and skips `8.28 GB` `merged_span_ref.i32`.
3. **Zero-Stall Raw-DEFLATE `AsyncMetadataScanner` + Off-GIL `/tmp` Mmap `ExtraWindowStream` (`~49,200` Total `32K` Steps)**:
   - Eliminates both the `39.8s` Rank-0 `meta_scanner.join()` wait and the `-12.7%` stock `extra_stream` GIL step tax (`#15938d9`), delivering `~49,200` `32K` steps (`~12.9B` tokens) inside `total_seconds ~ 21,465s <= 21,600s` (`target_train_wall=21420.0s`, `score_reserve_s=180.0s`, `post_reserve_s=30.0s`, bounded `epoch_cache <= 6`).

## Submission Artifact
- Directory: `/workspace/exp17l_v2_b06exact_fastmeta_6h`
- Tarball: `/workspace/exp17l_v2_b06exact_fastmeta_6h.tar.gz`
- Budget: `{"seconds": 21600, "test_time_adaptation": false}` (`target_train_wall = 21420.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`<= 0.100 – 0.108`** at 6h (`~49,200` steps on frozen `Inkling 2 Mini` `data_ref v2`).
- Wall time: `~21,455–21,480s` (`<= 21,600s` budget), `ok = True`.

## Next Step
- Hold staged (`Rule 3`, `/shared/long_run/sr-27` kept absent) until `exp17l_15m` (`job 16`) and `exp17l_1h` both confirm on 8xH100.
