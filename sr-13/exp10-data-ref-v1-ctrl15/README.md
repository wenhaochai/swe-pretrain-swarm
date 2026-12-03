# `[Data v1][15m]` `sr-13/exp10-data-ref-v1-ctrl15`

## Purpose & Protocol (`/opt/start/data_ref/DATA_TRACK.md`)

Personal 15-minute (`900 s`) paired reference control of `/opt/start/data_ref/` v1 (`sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, `nanotb/381 = 0.148053` in `3,572.87 s`), per `DATA_TRACK.md`:
> *"Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour."*

## Exact Zero-Math Diff vs `/opt/start/data_ref/` v1

1. **`budget.json`**: `{"seconds": 900, "test_time_adaptation": false}` (vs `{"test_time_adaptation": false}`), with `/shared/long_run/sr-13` absent.
2. **`train.py`**: `--target_train_wall` default `3490.0 -> 790.0` (preserving `nanotb/381`'s exact `110 s` post-loop EMA/SWA + scoring wall margin so total wall lands at `~873 s <= 900 s`).
3. **Zero-math `@torch.inference_mode()` & per-PID `/tmp` JIT-cache guards (`13:10 UTC` Scorer Safety + N0/N4 Prevention)**:
   - Per-UID/rank/PID `/tmp/nanotb_jit_...` cache directories in `train.py` and `model.py` (`TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `TMPDIR`) before `import torch` / `triton`.
   - `if not torch.is_inference_mode_enabled(): ctx.save_for_backward(...)` in `cuda_kernels.py`, `inkling_attn_fused.py`, `inkling_attnres.py`, `inkling_sconv.py`, `inkling_split_band.py`, `inkling_static_sconv.py`.
   - `@torch.inference_mode(False)` on `inkling_split_band.get_far_flash_spec` and `model.load`, plus `.is_inference()` version-counter guards in `model._M._get_head_weight`.
4. **Zero math, architecture, optimizer, LR, tokenizer, or data changes** relative to `/opt/start/data_ref/` v1 (`18L x 1024D`, `loop_num_passes = 1`, `SplitBand-FA3` `[L3, L9, L15]`, `SublayerScale(2.0, 0.5)`, `SmearGate`, `SystemBodyMacro + IsoHomoCopyTikTok`, `DualSurface`, `ShardedInklingMuonH`).
