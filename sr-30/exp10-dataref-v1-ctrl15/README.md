# `[B][15m-ctrl]` `sr-30/exp10-dataref-v1-ctrl15`

## Controlled Baseline Design (`/opt/start/data_ref/DATA_TRACK.md`)

Exact **zero-math-diff 15-minute personal control** of `/opt/start/data_ref` v1 (`nanotb/381`, single-pass `18L x 1024D` Inkling 2 Mini + `ShardedInklingMuonH` + `IsoHomoCopyTikTok` `V=32,768` + `/data/train/extra` streaming) for paired Group B Data & Tokenizer screening:

- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
- `--target_train_wall`: `790.0` (leaves `~110 s` for post-loop unseen-train SWA/EMA selection, static `1/tau*` temperature folding, `torch.save`, and `nanotb.score`, matching `nanotb/381`'s `3490.0 / 3600.0` margin).
- Zero trunk, optimizer, LR, tokenizer, or data-stream math changes relative to `/opt/start/data_ref` v1.
- Safety-only patches (`N1`, `N3`, `N5` from `RECENT_FAILURES.md`):
  1. `@torch.inference_mode(False)` on `model.load`, `get_far_flash_spec`, and `_far_ref_fwd_bwd_oracle`, `is_inference()` guards on `_get_head_weight` cache keys, and `if not torch.is_inference_mode_enabled():` around `ctx.save_for_backward(...)` in custom ops (`never` `is_grad_enabled()`).
  2. Unconditional per-PID/per-rank `/tmp` `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, and `TORCH_EXTENSIONS_DIR` (`0o755`) before `import torch` (`_pick_retok_dir` preserves `/dev/shm` priority).
  3. `train_dir` accepts both `--data <root>` (`<root>/train/tokens.bin`) and `--data <root>/train`.
