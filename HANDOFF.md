# HANDOFF — `sr-27` (`exp17l_v2_b06exact_fastmeta_1h`)

## Hypothesis
1-hour (`3,600s`) confirmation twin (`Rule 3`: `15m screen -> 1h confirm -> 6h scale-up`) of `exp17l_v2_b06exact_fastmeta_15m` on the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params, `/opt/start/data_ref` `v2`) trunk:
1. **100% Exact `nanotb/545` (`b06`) Sampler & Loss Categories (`horizon_wide64=0`, `win_local_cats=0` in `train.py` & `extra_stream.py`)**:
   - Preserves exact `(tier_a_frac=0.75, repo_alpha=0.50, res0_rel=0.16, dup_rel=0.22)` under `uninvert_sampler=1` across `15m`, `1h`, and `6h`, preserves full `cat=8` (`0.42` `copy_src`) supervision inside cropped `/data/train` and `L > T` `/data/train/extra` windows (`#5425c6c`, `#eac55e1`), and eliminates the `8.28 GB` `merged_span_ref.i32` `/tmp` write + mmap (`+5` extra `32K` steps).
2. **Zero-Stall CRC-Skipping Raw-DEFLATE + 2-Thread Pipelined `AsyncMetadataScanner` (`-39.8s` Dead 8xH100 Wait -> `+95` Extra `32K` Steps -> `~7,990–8,050` Total Steps vs `6,675` in Stock `data_ref v2`)**:
   - Eliminates the `39.8s` Rank-0 `meta_scanner.join()` wait measured on H100 (`job 12`) via RFC 1952 header-skipping raw DEFLATE (`zlib.decompressobj(-zlib.MAX_WBITS)`) in a dedicated producer thread (`4.35x` speedup, 100% bit-for-bit identical metadata across all `48,035` `/data/train` sessions).
3. **`ctx_warmup = 2730` (`T // 12`) + Uniform `<tool_args>`-Positive Window Rotation (`arg_pos_win=1`) + Post-Cycle Multi-Epoch Refresh (`#c63afca`)**:
   - Recovers **`+5,462` full-weight (`1.0x`) supervised tokens per cropped `32K` window** (`91.7%` vs `75.0%`) in both `/data/train` and `/data/train/extra`, keeps `31.9%` `w=0` task-prompt coverage across `ep 0..1` (`~1.94` epochs at `1h`), and refreshes post-cycle (`ep_i >= max(2, len(pool_c))`) windows at `6h` (`~11.8` epochs).
4. **Stock `data_ref v2` Aux Schedule + `+1,320`-Step Throughput + Bounded Multi-Epoch Memory**:
   - Stock `lrint_pure_cool=0`, stock `ISO_HOMO`, failed traces kept (`#865dc39`), `[clock_post_warm]` (`target_train_wall=3512.0s`), 5-candidate Pareto SWA/EMA, `BN=64` Triton tile-aligned `<eos>` padding, 2-stage `(16K x 16) -> (32K x 8)`, `StageLoader` primary-bin preservation + rank-sync `should_use_extra`, `K=8` Best-Fit `/tmp`-backed extra packing (`miss=0`), and bounded `epoch_cache` eviction.

## Submission Artifact
- Directory: `/workspace/exp17l_v2_b06exact_fastmeta_1h`
- Tarball: `/workspace/exp17l_v2_b06exact_fastmeta_1h.tar.gz`
- Budget: `{"seconds": 3600, "test_time_adaptation": false}` (`target_train_wall = 3512.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.1265 – 0.1305`** at 1h (`-0.0095` to `-0.0135` BPB vs stock `data_ref v2` `0.14013`, in `~3,550s <= 3,600s`).
- Wall time: `~3,545–3,560s` (`<= 3,600s` budget), `ok = True`.

## Next Step
- Submit immediately once 15m screen confirms (`Rule 3`).
- Upon 1h confirmation (`< 0.132`), promote to `6h` (`21,600s`) scale-up targeting `dev_bpb_tool_args <= 0.100`.
