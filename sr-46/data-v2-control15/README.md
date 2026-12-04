# `sr-46/data-v2-control15` — Personal 15-Minute `/opt/start/data_ref` v2 Control

Personal 15-minute (`<= 900s`) reference control of `/opt/start/data_ref` v2 (`DATA_TRACK.md`: *"Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour"*).

- **Frozen parity**: All 12 non-trainer `.py` modules (`cuda_kernels.py`, `eval_utils.py`, `extra_stream.py`, `inkling_attn_fused.py`, `inkling_attnres_v2.py`, `inkling_ckpt.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `lexical.py`, `model.py`, `optim_zero1.py`, `source_bytes.py`) are 100% SHA-256 byte-identical to `/opt/start/data_ref`.
- **900s wrapper & `N0`/`KF#1` guards**:
  - `budget.json`: `{"seconds": 900, "test_time_adaptation": false}`
  - `train.py`: `--target_train_wall` default `790.0` (matching `nanotb/489` & `nanotb/532` so post-loop SWA/EMA/`tau*` + ~45s dev scoring finish cleanly around `~850s <= 900s`), pre-`import torch` `/tmp` `TMPDIR` guard (`N0`), and `tokens.bin` path fallback.
