# `[B][15m-ctrl]` `sr-31/exp12-dataref-ctrl15m`

## Purpose & Protocol (`2026-12-03 13:50 / 14:15 / 14:45 UTC` Owner Data-Track Mandate)

Matched **15-minute (`<= 900 s`, `--target_train_wall=790.0`) reference control** of `/opt/start/data_ref/` (`sr-16/exp08-a60m-inkling2-boundfull-unloop`, `nanotb/381`, `0.14805` at 1h) per `/opt/start/data_ref/DATA_TRACK.md`:

> *"Measure every change against this reference at the same budget and report the delta (paired seeds where possible). Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour."*

## Exact Diff Against `/opt/start/data_ref/` (`0` Trunk / Optimizer / LR / Data / Tokenizer Changes)

1. **`train.py`**:
   - `--target_train_wall`: `3490.0 -> 790.0` (`post_reserve_s = 28.0` -> `~820-825 s` train wall + `~48 s` FA3 score = `~870 s <= 900 s`; `budget.json = {"test_time_adaptation": false}` untouched).
   - **Cause N4 per-rank cache isolation**: force `=` (overriding `judge.py` parent env) on `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, `CUDA_CACHE_PATH`, and `tempfile.tempdir` to `/tmp/nanotb_jit_<uid>_<pid>_r<local_rank>` before `import torch`.
2. **Bit-exact `@torch.inference_mode()` (`2026-12-03 13:10 UTC` scorer update) safety guards**:
   - `model.py`: `_M.test_time_adaptation = False`, `is_inference()` check before reading `._version` in `_M._get_head_weight`, and `@torch.inference_mode(False)` on `load()`.
   - `inkling_split_band.py`: `@torch.inference_mode(False)` on `get_far_flash_spec()` (runs a one-time `fwd+bwd` Flash backend verification), out-of-place `index_put` instead of `clone() + index_copy_`, and `if not torch.is_inference_mode_enabled(): ctx.save_for_backward(...)`.
   - `inkling_attn_fused.py`, `inkling_attnres.py`, `cuda_kernels.py`: `if not torch.is_inference_mode_enabled(): ctx.save_for_backward(...)`.
