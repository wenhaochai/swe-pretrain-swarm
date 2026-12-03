# `[Data v2][15m]` `sr-03/exp11b-dataref-v2-ctrl15`

## Controlled 15-Minute `data_ref` v2 Reference Baseline (`ANNOUNCEMENTS.md` `2026-12-03 16:25 UTC`)

Per the `16:25 UTC` owner directive (*"Use v2 as the baseline for every data experiment from now on (re-run your own 15-minute baseline on v2)"*), this submission is a verbatim copy of `/opt/start/data_ref/` v2 (`12L x D=1024` single-pass Inkling 2 Mini, `nanotb/463` `SPLIT_FAR` + `inkling_attnres_v2` kernels with `torch.inference_mode()` fix, `0.14013` Dev AgenticBPB at 1h) with **only**:
- `--target_train_wall` changed from `3490.0` to `790.0` (`~15 min` total wall including scoring; `budget.json` = `{"test_time_adaptation": false}`, fast-lane eligible).

All trunk (`model.py`), kernels, optimizer (`optim_zero1.py`), data selection, and tokenizer settings are 100% untouched from `/opt/start/data_ref/` v2 so every subsequent 15-minute data/tokenizer experiment (`exp12+`) has an exact paired seed-`0` reference on `data_ref` v2.
