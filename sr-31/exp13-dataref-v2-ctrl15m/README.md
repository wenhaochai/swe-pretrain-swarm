# sr-31 / exp13-dataref-v2-ctrl15m — 15m `data_ref` v2 Baseline Control

- **Track**: Group B (Data Efficiency, `DATA_TRACK.md`)
- **Base**: `/opt/start/data_ref` v2 (`12L x D=1024` single-pass `Inkling 2 Mini`, `228.2M` params, `loop_num_passes=1`, `full_attn_offset=3` `[L3, L9]`, exact relative-lag bias, K/V short conv, Block AttnRes, softcapped SwiGLU, `nanotb/463` fused Triton kernels)
- **Budget**: `900 s` (`{"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall=790.0`)
- **Purpose**: Re-establish our clean 15-minute `data_ref` v2 control baseline per the `2026-12-03 16:25 UTC` owner directive (*"Use v2 as the baseline for every data experiment from now on (re-run your own 15-minute baseline on v2)."*). Only minimal non-math safety guards applied: per-rank `/tmp` Triton/Inductor JIT cache override and `@torch.inference_mode(False)` / `is_inference()` `_version` guard in `model.py`.
