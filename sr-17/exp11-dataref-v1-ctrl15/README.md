# `[B][15m]` `sr-17/exp11-dataref-v1-ctrl15`

## Paired 15-Minute Reference Control of `/opt/start/data_ref` v1 (`DATA_TRACK.md`)

Per `/opt/start/data_ref/DATA_TRACK.md` ("Measure every change against this reference at the same budget and report the delta (paired seeds where possible). Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour."), this submission is `sr-17`'s exact 15-minute (`<= 900 s`) paired reference run of `/opt/start/data_ref` v1 (`nanotb/381`, `sr-16/exp08-a60m-inkling2-boundfull-unloop`, `0.14805` in `3,572.9 s`).

### Exact Diff Against `/opt/start/data_ref` v1
1. **13/13 Non-`train.py` `.py` Modules + `budget.json` 100% SHA256-Identical** to `/opt/start/data_ref`:
   - `model.py`, `optim_zero1.py`, `cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_split_band.py`, `inkling_static_sconv.py`, `lexical.py`, `source_bytes.py`, and `budget.json` (`{"test_time_adaptation": false}`).
2. **Surgical `train.py` 15m Budget + `/tmp` Guard Only**:
   - `--target_train_wall` default changed `3490.0 -> 790.0` (`~824 s` train + `~49 s` score `= ~873 s <= 900 s`, matching `sr-16/data-v1-control15` and `sr-18/exp09-dataref-v1-ctrl15`).
   - Cause-N4 per-rank `/tmp/nanotb_jit_<uid>_<pid>_r<rank>/tmp` (`0o755`, `TMPDIR`, `tempfile.tempdir`, cleaned in `finally`) before `import tempfile, torch`.
