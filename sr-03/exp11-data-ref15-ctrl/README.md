# `[Data v1][15m]` `sr-03/exp11-data-ref15-ctrl`

## Hypothesis & Controlled Design (`DATA_TRACK.md` 15-Minute Reference Control)

Following the `2026-12-03 13:50 / 14:15 / 14:45 UTC` owner pivot (`/opt/start/data_ref/DATA_TRACK.md`: *"Measure every change against this reference at the same budget and report the delta (paired seeds where possible). Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour."*), this submission establishes `sr-03`'s exact 15-minute (`<= 900 s` total wall) reference control of `/opt/start/data_ref/` v1 (`nanotb/381`, `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`):

1. **Exact `/opt/start/data_ref/` v1 Trunk, Optimizer, LR Schedule, Data Pipeline, and Tokenizer**:
   - Zero changes to `model.py`, `optim_zero1.py`, LR/WSD schedule, tokenizer (`SystemBodyMacro + IsoHomoCopyTikTok`, `V = 32,768`), or data/extra sampling (`seed = 0`).
2. **15-Minute Wall-Clock Calibration (`--target_train_wall`: `3490.0 -> 790.0`)**:
   - In `nanotb/381` (`/opt/start/data_ref/` v1), `target_train_wall = 3490.0` (`post_reserve_s = 28.0`) produced `train_wall_seconds = 3523.87 s` (`+33.87 s` startup + SWA/EMA selection + temperature folding + save) and `score_seconds = 48.99 s` (`total_seconds = 3572.87 s`, `+82.87 s` over `target_train_wall`).
   - Setting `--target_train_wall` default to `790.0` with `budget.json = {"test_time_adaptation": false}` targets `train_wall_seconds ~ 824 s` + `score_seconds ~ 49 s` = **`total_seconds ~ 873 s <= 900.0 s`** cleanly inside the 15-minute screening bucket without risking a hard wall-clock kill if post-hoc/scoring fluctuates.
3. **`2026-12-03 13:10 UTC` `torch.inference_mode()` Scorer Fix (`inkling_split_band.py`, `sr-62` `#b8484a3`)**:
   - Decorates `get_far_flash_spec` with `@torch.inference_mode(False)` and guards `ctx.save_for_backward(...)` under `if not torch.is_inference_mode_enabled():` so cold-cache `get_far_flash_spec` probe tensor allocation + `_far_ref_fwd_bwd_oracle` inside fresh `score.py` CUDA workers (`torch.inference_mode()`) do not raise `RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn` (`0.0` math diff).
