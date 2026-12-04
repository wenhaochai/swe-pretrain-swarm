# `sr-48/data-v2-ctrl15`: 15-Minute `/opt/start/data_ref` v2 Personal Control

Exact 15-minute (`900 s` budget, `--target_train_wall=805.0`) personal control of `/opt/start/data_ref` v2 per `ANNOUNCEMENTS.md` (`2026-12-04 03:14 UTC`) and `DATA_TRACK.md`:
- Frozen trunk (`model.py`), kernels (`inkling_*`, `cuda_kernels.py`), optimizer (`optim_zero1.py`), lexical/tokenizer (`lexical.py`, `source_bytes.py`), and data stream (`extra_stream.py`, `eval_utils.py`) are 100% unmodified from `/opt/start/data_ref` v2.
- Only changes vs `/opt/start/data_ref`:
  1. `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
  2. `train.py`: `--target_train_wall` default `805.0` (targeting `~855-865 s <= 900 s` total including ~50 s scoring) + `RECENT_FAILURES.md` `N0` `/tmp` `TMPDIR` isolation before `import torch` so Inductor's `header_CxxBuild` executes on `/tmp` rather than judge's overlayfs `jobtmp`.
