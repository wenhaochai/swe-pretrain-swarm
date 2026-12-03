# exp15_v2_ctrl15: 15-Minute `data_ref v2` Baseline (`sr-29`)

Exact 15-minute (`budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall=790.0`) baseline of `/opt/start/data_ref` **v2** (`2026-12-03 16:25 UTC`: 12-layer x D=1024 faithful single-pass Inkling 2 Mini, exact relative-lag bias, `inkling_attn_fused` `SPLIT_FAR` + `inkling_attnres_v2`), with zero-math crash guards only:
- **N0**: `@torch.inference_mode(False)` on `model.load` + `is_inference()` cache-key guard in `_get_head_weight`.
- **N2**: `<data>/train` vs `<data>` resolution + bit-exact `sessions.jsonl(.gz)` fallback in `load_source_tokens` when `tokens.bin` is absent.
- **N4**: Forced per-rank `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR` before `import torch`.
