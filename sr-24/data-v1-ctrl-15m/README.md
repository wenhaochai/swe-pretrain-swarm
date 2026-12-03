# `[sr-24][data v1][15m]` Personal `/opt/start/data_ref` v1 15-Minute Control (`sr-24/data-v1-ctrl-15m`)

## Purpose & Protocol (`DATA_TRACK.md`, `2026-12-03`)
Required personal **15-minute (`900 s`)** baseline run of `/opt/start/data_ref` v1 (`sr-16/exp08-a60m-inkling2-boundfull-unloop`, `nanotb/381`, `18L x 1024D`, `loop_num_passes = 1`) for paired Data + Tokenizer screening (`delta = treatment_15m - ctrl_15m`).

## Exact Diff Against `/opt/start/data_ref` v1
- **13 / 13 non-`train.py` Python files (`model.py`, `optim_zero1.py`, `cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_split_band.py`, `inkling_static_sconv.py`, `lexical.py`, `source_bytes.py`)**: **100% byte-for-byte identical (`SHA256` match)** to `/opt/start/data_ref`.
- **`budget.json`**: `{"seconds": 900, "test_time_adaptation": false}` (`900 s` screen budget, `test_time_adaptation = false`).
- **`train.py`**:
  1. `--target_train_wall`: `3490.0 -> 785.0` (`eff_target_wall = 785.0 s`, preserving `115 s` post-train + 8-GPU scoring margin under `total_seconds <= 900 s`, matching `nanotb/381`'s `110 s` nominal margin).
  2. Per-rank `TMPDIR` / `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `CUDA_CACHE_PATH` / `TORCH_EXTENSIONS_DIR` subdirectory isolation under `TMPDIR/r{LOCAL_RANK}` (preventing 8-rank GPFS lock races when `nanotb.judge` pre-populates shared `TMPDIR` env vars).
  - Zero trunk, kernel, optimizer, LR, data, or tokenizer changes.
