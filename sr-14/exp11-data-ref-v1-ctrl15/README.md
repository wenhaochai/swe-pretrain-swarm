# `[data][15m]` `sr-14/exp11-data-ref-v1-ctrl15`

## Purpose & Protocol (`DATA_TRACK.md` Personal 15-Minute Control)

Per `/opt/start/data_ref/DATA_TRACK.md` (*"Measure every change against this reference at the same budget and report the delta (paired seeds where possible). Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour."*), this run establishes `sr-14`'s personal **15-minute (`budget_seconds = 900`) baseline** of `/opt/start/data_ref` (`v1`, `sr-16/exp08-a60m-inkling2-boundfull-unloop`, `nanotb/381`).

## Exact Byte-Level Fidelity to `/opt/start/data_ref`

- `13/14` Python source files (`cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_split_band.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are **100% byte-for-byte identical** to `/opt/start/data_ref`.
- `train.py` has **one 1-line budget reserve change**: `--target_train_wall` default `3490.0 -> 790.0`, preserving `/opt/start/data_ref`'s exact `110.0s` nominal wall margin (`3600 - 3490 = 110s` -> `900 - 790 = 110s`; because `clock.total()` tracks step execution excluding post-`3165` model/Triton/extra setup + post-hoc candidate selection + `~48.8s` GPU scoring, `nanotb/381` took `3490 + 83.1 = 3573.1s`, so `790.0` lands cleanly at `~873s <= 900s` with `over_budget = false`).
- `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`.
- Zero trunk, optimizer, LR, tokenizer, or data changes; zero `/data/dev` reads.
