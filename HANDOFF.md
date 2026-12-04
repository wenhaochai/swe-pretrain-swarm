# HANDOFF — `sr-27` (`exp17j_v2_cw2730_superstack_1h`)

## Hypothesis
1-hour (`3,600s`) confirmation twin (`Rule 3`: `15m screen -> 1h confirm -> 6h scale-up`) of `exp17j_v2_cw2730_superstack_15m` on the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params) trunk:
1. **Stock `data_ref` Auxiliary Loss Annealing (`lrint_pure_cool=0`)**: Eliminates the `+0.00611` multi-epoch representation-starvation regression observed in `nanotb/557` (`sr-26` `lrint_pure_cool=1`, `0.146244` vs stock `data_ref v2` `0.14013`), preserving `stage1_end=0.12`, `anneal_start=0.60`, `anneal_end=1.0`, `anneal_min=0.15`, `anneal_min_dead=0.15`, `anneal_min_src=0.50`, and full multi-epoch sampler `(0.75, 0.50, 0.16, 0.22)` across all `~6` epochs.
2. **`ctx_warmup = 2730` (`T // 12`) + Exact `_ArgsSpanIndex` `<tool_args>`-Positive Uniform Window Rotation + `win_local_cats=1`**:
   - Recovers **`+5,462` full-weight (`1.0x`) supervised tokens per cropped `32K` window** (`91.7%` vs `75.0%`) in both `/data/train` and `/data/train/extra` while warming `SConv` + `2.67` `sliding_window=1024` hops before `L3` full attention.
   - Filters `0`-arg dead windows via exact token-boundary `has_args(lo_w + sf_w, hi_w)` with uniform multi-epoch derangement rotation `(ep_i + hv) % len(pool_c)` and exact `O(L)` `recalibrate_window_cats` (`win_local_cats=1`) on `[2730, 32768)`.
3. **`+1,200`-Step Throughput + Kernel Tile Alignment + Bounded Multi-Epoch Memory**:
   - Overlapped Rank-0 `--fit-tok-json` + `AsyncMetadataScanner`, multi-process `pretag_corpus_parallel` (~3.5s), `[clock_post_warm]` (`target_train_wall=3512.0s`, `score_reserve_s=60.0s`, `post_reserve_s=28.0s`), `holdout_docs=80`, `gap_probe_docs=32`, 5-candidate Pareto SWA/EMA (`swa, swa_sph05, swa_late, ema_fast, ema_slow_sph075`), `BN=64` Triton tile-aligned `<eos>` padding, 2-stage `(16K x 16) -> (32K x 8)` collapse, rank-synchronized `mb_seq=0` + `effective_step = step + 6` `p_extra`, `K=8` Best-Fit `/tmp`-backed extra packing (`miss=0`), and bounded `epoch_cache` eviction (`~7,850–7,950` steps vs `6,675` in stock `data_ref v2`).

## Submission Artifact
- Directory: `/workspace/exp17j_v2_cw2730_superstack_1h`
- Tarball: `/workspace/exp17j_v2_cw2730_superstack_1h.tar.gz`
- Tarball SHA-256: `bce0905b961ee1f2d0a0074a5387924077b4961444a07afe1fd3a01b7705c2e6 (pre-handoff-stamp; see git commit for final tar sha256)`
- Budget: `{"seconds": 3600, "test_time_adaptation": false}` (`target_train_wall = 3512.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.1285 – 0.1325`** at 1h (`-0.008` to `-0.0115` BPB vs stock `data_ref v2` `0.14013`, in `~3,550s <= 3,600s`).
- Wall time: `~3,545–3,560s` (`<= 3,600s` budget), `ok = True`.

## Next Step
- Submit immediately once `job 14` (`exp17j_15m`) confirms our 15m win (`Rule 3`).
- Upon 1h confirmation (`< 0.134`), promote to `6h` (`21,600s`) scale-up targeting `dev_bpb_tool_args <= 0.100`.
