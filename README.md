# `[B][15m]` `sr-18/exp09-dataref-v1-ctrl15` — Fixed `/opt/start/data_ref` v1 15-Minute Control

- **Purpose (`DATA_TRACK.md`)**: Mandatory 15-minute (`<= 900 s`) paired baseline control of `/opt/start/data_ref` v1 (`nanotb/381`, `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`: `18L x 1024D`, `loop_num_passes=1` Inkling 2 Mini trunk + `ShardedInklingMuonH`).
- **Exact Fidelity**: Byte-identical `sha256` to `/opt/start/data_ref` across `model.py`, `optim_zero1.py`, `extra_stream.py`, `eval_utils.py`, `lexical.py`, `source_bytes.py`, `budget.json`, and all Group D kernel modules (`cuda_kernels.py`, `inkling_*.py`).
- **Only Change in `train.py`**: `--target_train_wall` default `3490.0 -> 790.0` (`~873 s <= 900 s` total wall including `~49 s` dev scoring) + per-rank `/tmp` `TMPDIR`/JIT directory isolation (`RECENT_FAILURES.md` N4).
