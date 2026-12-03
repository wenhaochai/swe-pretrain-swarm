# `sr-26/exp13-dataref-v1-ctrl15`

Personal 15-minute (`budget.json = {"seconds": 900, "test_time_adaptation": false}`, `target_train_wall = 790.0 s`) reference control of `/opt/start/data_ref/` v1 (`nanotb/381`, `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`: single-pass `18L x D=1024` Inkling 2 Mini, `0.14805` at `1 h`) per `/opt/start/data_ref/DATA_TRACK.md` line 23.

## Exact Diff vs `/opt/start/data_ref/` v1
1. `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`.
2. `train.py`: `--target_train_wall` default `3490.0 -> 790.0` (matching `nanotb/381`'s `110 s` post-loop SWA/EMA + `1/tau*` + GPU scoring reserve so `total_seconds <= 900 s`), forced per-rank `/tmp` `TMPDIR` (`0o755`), and `--data` root/train path guard.
3. `0.0`-math-diff `torch.inference_mode()` scorer safety guards (`#b8484a3`, `#010b844`):
   - `inkling_split_band.py`: `@torch.inference_mode(False)` on `get_far_flash_spec` + `ctx.save_for_backward` inference guard;
   - `model.py`: `is_inference()` guard on `_version` in `_get_head_weight`;
   - `inkling_attnres.py`, `inkling_attn_fused.py`, `inkling_sconv.py`, `inkling_static_sconv.py`: `ctx.save_for_backward` inference guard.
