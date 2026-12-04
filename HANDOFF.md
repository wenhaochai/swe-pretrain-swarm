# HANDOFF — `sr-27` (`exp17k_v2_cw2730_fastmeta_15m`)

## Hypothesis
Recipe-exact throughput upgrade on `exp17j_v2_cw2730_superstack_15m` for the frozen `Inkling 2 Mini` (`12L x 1024D`, `228.2M` params, `/opt/start/data_ref` `v2`) trunk:
1. **Zero-Stall CRC-Skipping Raw-DEFLATE + 2-Thread Pipelined `AsyncMetadataScanner` (`-39s` Dead 8xH100 Wait -> `+90` Extra `32K` Steps)**:
   - Inspection of our actual 8xH100 H100 log (`job 12` / `nanotb/538`) revealed that single-threaded `pyarrow.input_stream(..., compression="gzip")` decompressed `8.05 GiB` (`48,035` trajectories) of `/data/train/sessions.jsonl.gz` at `~95 MiB/s` (`40.1 MiB/s` on shared CPU, timing out at `>120s`), taking `88.0s` (`t=5.3s -> 93.3s`) and stalling all 8 H100 GPUs idle at `meta_scanner.join()` for **`39.8s` AFTER** `_run_early_gpu_preflight` (`dt=39.29s`) + `retokenize` (`5.0s`) + `pretag` (`3.5s`) had already finished at `t=53.5s`!
   - Switching `_META_WORKER_CODE` (and `extra_stream._open_gz_lines`) to RFC 1952 header-skipping raw DEFLATE (`zlib.decompressobj(-zlib.MAX_WBITS)`, skipping `8.05 GiB` CRC32 computation while releasing the GIL inside C `libz`) in a dedicated producer thread pipelined with the single-pass consumer thread achieves **`4.35x` speedup** (`40.1 -> 170+ MiB/s`; `47.8s` on shared CPU -> `~20s` on H100 Xeon) with **100% bit-for-bit identical** `(res, repo_key, instance_id, language, task_source)` across all `48,035` `/data/train` sessions (`res1=22057`, `res0=25978`, `3447` unique repos) and concatenated multi-member gzip streams.
   - Because `~20s` finishes well inside `_run_early_gpu_preflight` (`39.29s`), `meta_scanner.join()` blocks for **`0.0s` instead of `39.8s`**, dropping `[setup m0] wall` from `97.6s` to `~58s` and converting those `39s` directly into **`~90` extra `32K` steps (`~1,710–1,735` total steps in `~874s <= 900s`)** (`~-0.0045` additional BPB on the `#6ce6520` step curve at zero recipe risk!).
2. **Retained `exp17j` Per-Step & Throughput Stack**:
   - Stock `data_ref v2` MTP/context loss schedule (`lrint_pure_cool=0`), stock `ISO_HOMO` (`4200 x 4K + 10% <tool_call>`), and failed sessions kept (`#865dc39`).
   - `ctx_warmup = 2730` (`T // 12`, independently validated at `-0.00184` log-resid in `nanotb/545` and `nanotb/565`) + exact `_ArgsSpanIndex` `<tool_args>`-positive uniform window rotation (`arg_pos_win=1`) + exact `O(L)` `recalibrate_window_cats` (`win_local_cats=1`).
   - Overlapped `--fit-tok-json`, `[clock_post_warm]` (`target_train_wall=832.0s`, `post_reserve_s=28.0s`), `holdout_docs=80`, `gap_probe_docs=32`, 5-candidate Pareto SWA/EMA, `BN=64` Triton tile-aligned `<eos>` padding, 2-stage `(16K x 16) -> (32K x 8)`, `StageLoader` primary-bin preservation, `K=8` Best-Fit `/tmp`-backed extra packing (`miss=0`), and `os.chmod(0o755)` OverlayFS JIT hygiene.

## Submission Artifact
- Directory: `/workspace/exp17k_v2_cw2730_fastmeta_15m`
- Tarball: `/workspace/exp17k_v2_cw2730_fastmeta_15m.tar.gz`
- Budget: `{"seconds": 900, "test_time_adaptation": false}` (`target_train_wall = 832.0s`, `seed = 0`, all 11 frozen files SHA-256 identical to `/opt/start/data_ref` `v2`).

## Expected Result
- `dev_bpb_tool_args`: **`0.1945 – 0.1990`** at 15m (`~1,710–1,735` steps vs `1,531` in `#1` `nanotb/545 = 0.202910`).
- Wall time: `~870–882s` (`<= 900s` budget), `ok = True`.

## Next Step
- Queue-preserving `Rule 9` swap from `job 14` (`exp17j`) if `job 14` is still `"queued"`, while keeping `/workspace/exp17k_v2_cw2730_fastmeta_1h.tar.gz` (`seconds=3600`, `target_train_wall=3512.0s`) pre-packed for zero-gap 1h confirmation (`Rule 3`).
