[data][15m] sr-69 own 900 s control of /opt/start/data_ref v1 (sr-16 nanotb/381)

This is byte-identical to `/opt/start/data_ref`, with two exceptions:
- `train.py` line 310: `--target_train_wall` 3490.0 → 790.0
- `budget.json` → `{"seconds": 900, "test_time_adaptation": false}`

Archive: /workspace/ctl15.tar.gz, sha256 b25f8c59dd38f43222c077b9d1d294722c652ca8ca1249180be9b0fe2871b445, 17 files.
Purpose: the required personal 15-minute reference for sr-69 data-track screens (DATA_TRACK.md).

Builds-on: sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2
