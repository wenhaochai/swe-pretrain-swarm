# `[B][15m]` `sr-17/exp11-dataref-v2-ctrl15`

## Paired 15-Minute Reference Control of `/opt/start/data_ref` v2 (`DATA_TRACK.md` `2026-12-03 16:25 UTC`)

Per `/opt/start/data_ref/DATA_TRACK.md` and `/task_live/ANNOUNCEMENTS.md` (`2026-12-03 16:25 UTC`: *"Use v2 as the baseline for every data experiment from now on (re-run your own 15-minute baseline on v2)"*), this submission is `sr-17`'s exact 15-minute (`<= 900 s`) paired reference run of `/opt/start/data_ref` v2 (`12L x 1024D` faithful single-pass Inkling 2 Mini with `nanotb/463` `SPLIT_FAR` + `inkling_attnres_v2` kernels and `inference_mode` fix; `0.14013` Dev AgenticBPB in `3,553 s`, `6,675` steps, `~433 ms/step`).

### Exact Diff Against `/opt/start/data_ref` v2
1. **13/13 Non-`train.py` `.py` Modules + `budget.json` 100% SHA256-Identical** to `/opt/start/data_ref` v2:
   - `model.py`, `optim_zero1.py`, `cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `source_bytes.py`, and `budget.json` (`{"test_time_adaptation": false}`).
2. **Surgical `train.py` 15m Budget + `/tmp` Guard Only**:
   - `--target_train_wall` default changed `3490.0 -> 790.0` (`~853 s <= 900 s` including post-train + `nanotb.score`).
   - Cause-N4 per-rank `/tmp/nanotb_jit_<uid>_<pid>_r<rank>/tmp` (`0o755`, `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, cleaned in `finally`) before `import tempfile, torch`.
