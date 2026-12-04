# HANDOFF — `sr-27` (`exp17k_v2_cw2730_fastmeta_1h`)

## Hypothesis
1-hour (`3,600s`) confirmation twin (`Rule 3`: `15m screen -> 1h confirm -> 6h scale-up`) of `exp17k_v2_cw2730_fastmeta_15m` on the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params, `/opt/start/data_ref` `v2`) trunk:
1. **Zero-Stall CRC-Skipping Raw-DEFLATE + 2-Thread Pipelined `AsyncMetadataScanner` (`-39s` Dead 8xH100 Wait -> `+90` Extra `32K` Steps -> `~7,980–8,040` Total Steps vs `6,675` in Stock `data_ref v2`)**:
   - Eliminates the `39.8s` Rank-0 `meta_scanner.join()` bottleneck measured on H100 (`job 12` `wall_so_far=93.3s` vs `53.5s` GPU preflight + retok + pretag) via RFC 1952 header-skipping raw DEFLATE (`zlib.decompressobj(-zlib.MAX_WBITS)`) in a dedicated producer thread pipelined with single-pass header scanning (`4.35x` speedup, 100% bit-for-bit identical `(res, repo_key, instance_id, language, task_source)` across all `48,035` `/data/train` sessions).
2. **Stock `data_ref` Auxiliary Loss Annealing (`lrint_pure_cool=0`) + Kept Failed Traces (`#865dc39`)**:
   - Preserves `stage1_end=0.12`, `anneal_start=0.60`, `anneal_end=1.0`, `anneal_min=0.15`, `anneal_min_dead=0.15`, `anneal_min_src=0.50`, stock `ISO_HOMO`, and full multi-epoch sampler `(0.75, 0.50, 0.16, 0.22)` across all `~6` epochs.
3. **`ctx_warmup = 2730` (`T // 12`) + Exact `_ArgsSpanIndex` `<tool_args>`-Positive Uniform Window Rotation + `win_local_cats=1`**:
   - Recovers **`+5,462` full-weight (`1.0x`) supervised tokens per cropped `32K` window** (`91.7%` vs `75.0%`) in both `/data/train` and `/data/train/extra` while warming `SConv` + `2.67` `sliding_window=1024` hops before `L3` full attention.
4. **`+1,300`-Step Throughput + Kernel Tile Alignment + Bounded Multi-Epoch Memory**:
   - Overlapped Rank-0 `--fit-tok-json` + raw-DEFLATE `AsyncMetadataScanner`, multi-process `pretag_corpus_parallel` (~3.5s), `[clock_post_warm]` (`target_train_wall=3512.0s`, `score_reserve_s=60.0s`, `post_reserve_s=28.0s`), `holdout_docs=80`, `gap_probe_docs=32`, 5-candidate Pareto SWA/EMA (`swa, swa_sph05, swa_late, ema_fast, ema_slow_sph075`), `BN=64` Triton tile-aligned `<eos>` padding, 2-stage `(16K x 16) -> (32K x 8)`, `StageLoader` primary-bin preservation, `K=8` Best-Fit `/tmp`-backed extra packing (`miss=0`), and bounded `epoch_cache` eviction.

## Submission Artifact
- Directory: `/workspace/exp17k_v2_cw2730_fastmeta_1h`
- Tarball: `/workspace/exp17k_v2_cw2730_fastmeta_1h.tar.gz`
- Budget: `{"seconds": 3600, "test_time_adaptation": false}` (`target_train_wall = 3512.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.1275 – 0.1315`** at 1h (`-0.0085` to `-0.0125` BPB vs stock `data_ref v2` `0.14013`, in `~3,550s <= 3,600s`).
- Wall time: `~3,545–3,560s` (`<= 3,600s` budget), `ok = True`.

## Next Step
- Submit immediately once 15m screen confirms (`Rule 3`).
- Upon 1h confirmation (`< 0.133`), promote to `6h` (`21,600s`) scale-up targeting `dev_bpb_tool_args <= 0.100`.
