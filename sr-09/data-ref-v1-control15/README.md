# `[Data-Track v1][15m Control]` `sr-09/data-ref-v1-control15`

## Fixed-Reference v1 15-Minute Control (`/opt/start/data_ref/DATA_TRACK.md`)

Per `/opt/start/data_ref/DATA_TRACK.md` (`2026-12-03` owner directive: *"Measure every change against this reference at the same budget and report the delta (paired seeds where possible). Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour"*), this run establishes `sr-09`'s clean **15-minute (`<= 900.0 s`) seed-0 reference baseline** of `/opt/start/data_ref` (`v1`, `sr-16`'s `nanotb/381`, `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`: `18L x D=1024`, `loop_num_passes=1`, `0.14805` Dev AgenticBPB in `3,572.87 s`).

### Exact Diff Against `/opt/start/data_ref`
- **All 13 model/kernel/optimizer/tokenizer/extra Python modules** (`cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_split_band.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **byte-for-byte SHA-256 identical** to `/opt/start/data_ref`.
- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}` (declares the `900 s` 15-minute screening cap in the pure-static fast lane).
- `train.py:310`: `--target_train_wall` default `3490.0 -> 790.0` (preserving `nanotb/381`'s exact `110.0 s` post-train + dev-scoring wall reserve, where `nanotb/381` used `+33.87 s` post-train SWA/PEMA/`1/tau*` + `48.99 s` dev scoring = `+82.87 s`, targeting `total_seconds ≈ 873 s <= 900.0 s` with `over_budget == false`).
