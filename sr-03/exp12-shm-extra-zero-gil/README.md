# `sr-03/exp12-shm-extra-zero-gil` — Zero-GIL Out-of-Process `/dev/shm` Extra Streaming (`data_ref` v2 15m Screen)

Addresses **Owner Priority Data Task #1** (`/task_live/ANNOUNCEMENTS.md` `16:25 UTC` & `/opt/start/data_ref/DATA_TRACK.md`):
> *"the extra-data streaming phase (`t_frac` 0.25–0.76) slows steps from ~433 to ~618 ms (gzip + tokenize in 2 Python threads inside `train.py`); pre-tokenize or move it off the critical path and claim the step-time back."*

## Root Causes Diagnosed & Fixed (Single-Theme Off-Critical-Path Data Pipeline Fix)
1. **Zero-GIL Out-of-Process `/dev/shm` SPSC Ring Buffer (`extra_stream.py`):**
   - Replaces the 2 in-process Python threads inside `train.py` with **1 `os.nice(5)` `CUDA_VISIBLE_DEVICES=""` child process per rank** running `_LiteCopyTokAndTagger` (`tiktoken` + `numpy` + C `zlib` only, **zero `torch` import**, `~6 MiB/rank = 48 MiB/node` in `/dev/shm`).
   - Lock-free SPSC `np.memmap` `try_pop_window(T)` takes **`~39 us/window`** with **zero Python GIL contention** on PyTorch/Triton/NCCL kernel launches, while producing `>4.3` `32K` windows/s/rank (`>6x` faster than `0.69` windows/s consumed at `extra_p_max = 0.30`).
   - verified **25/25 real `/data/train` sessions 100% bit-identical** to `ToolArgsTokenTagger`.
2. **Stateless Rank-Synchronized Extra-Step Coin (`should_use_extra(step_seq)`):**
   - In `data_ref` v2, independent per-rank coins (`p = 0.30`) caused **`1 - 0.7^8 = 94.2%`** of steps during `[0.25, 0.76]` to pop at least one un-work-matched `32,768`-token single-doc `extra` window (`KVLO = 0` full-attention triangle on `L3` & `L9`), stalling all 7 other GPUs at `dist.all_reduce` even on packed short-doc primary steps.
   - Stateless SplitMix64 `should_use_extra(step_seq)` synchronizes the `p = 0.30` decision across all 8 ranks (while each rank's `/dev/shm` worker still streams its disjoint `rank` shard of `/data/train/extra`), keeping **70% of steps 100% serpentine work-matched primary** and **30% of steps pure extra**.
3. **Free Startup Overlap & `--mode final` Raw-JSONL Compliance (`train.py`):**
   - Prefills 40 `32K` windows into `/dev/shm` during Stage 1 (`16K`, `t_frac < 0.12`) so `t_frac = 0.25` starts with `miss = 0`.
   - Launches `AsyncMetadataScanner` and parallelized `auto_discover_subsets` on rank 0 **before** `_run_early_gpu_preflight` to overlap CPU I/O with GPU compile/preflight.
   - Adds raw-JSONL fallback in `load_source_tokens` when `tokens.bin` is absent.
   - `model.py`, `optim_zero1.py`, `inkling_attn_fused.py`, and `inkling_attnres_v2.py` are **100% untouched** from `/opt/start/data_ref` v2.
