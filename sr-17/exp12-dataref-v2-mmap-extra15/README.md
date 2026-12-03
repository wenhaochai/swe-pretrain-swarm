# `[B][15m]` `sr-17/exp12-dataref-v2-mmap-extra15`

## Paired 15-Minute Group-B Data-Pipeline Screen on Frozen `/opt/start/data_ref` v2 (`target_train_wall=790.0`)

Single-axis Group-B throughput + cursor-integrity experiment paired directly against `sr-17/exp11-dataref-v2-ctrl15` (`job=1`) on frozen `data_ref` v2 (`12L x 1024D`, `I=3072`, `H=16`, `KV=4`, `head_dim=64`, `loop_num_passes=1`, `full_attn_offset=3`).

### Exact Changes vs `sr-17/exp11-dataref-v2-ctrl15` (`12/12` Trunk/Kernel/Optim Files SHA256-Identical)
1. **Zero-GIL `/dev/shm` SPSC `mmap` Ring Buffers + 2-Worker LPT Subset Partitioning (`extra_stream.py`)**:
   - Eliminates `t_frac 0.25–0.76` in-process Python GIL contention (`~618 -> ~433 ms/step`, reclaiming `~185 ms/step`) by running `n_workers=2` lightweight zero-torch `python -I -B -u` subprocesses per rank (`_LiteCopyTikTok` + `_LiteTagger`, `start_new_session=False`, auto-reaped on `stop()` / `finally:` / `atexit`).
   - Places SPSC `mmap` ring buffers (`224` slots/rank) in RAM `tmpfs` (`/dev/shm`, `408 us/pop`) instead of GPFS (`/tmp`, `16.4 ms/pop`), delivering `3.67` `32K` windows/s/rank (`6.3x` GPU demand at `p_extra=0.30`).
   - Pre-warms `ExtraWindowStream` at `init_T=32768` before kernel warmup without wiping pre-warmed `32K` slots during Stage 1 (`16K`).
2. **Non-Skipping `StageLoader` Primary Cursor (`train.py`)**:
   - Advances per-rank primary bin cursor `prim_idx` only when a primary `/data/train` bin is consumed (instead of skipping `~12%` of Epoch-0 `/data/train` bins during `extra` interleaving), with exact Rank-0 `(ep_next, frac_next)` broadcast at stage transitions.
3. **100% Bit-Exact Pre-Clock Startup Acceleration (`train.py`)**:
   - Cgroup-aware `RAYON_NUM_THREADS=16` on Rank 0 + overlapped async `auto_discover_subsets` + `map(pb.__getitem__, body_ids.tolist())` + multi-threaded per-rank `pretag_corpus_parallel` + `/dev/shm` `_jit_root`, converting saved pre-clock wall seconds 1-for-1 into extra GPU training steps inside `target_train_wall=790.0`.
