# `[data+tok v1][15m]` `sr-10/dataref-v1-ctrl15m`

Builds-on: `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2` (`/opt/start/data_ref` v1, `nanotb/381` = `0.14805`)
Claim: `#c7eac44` (arch handoff: `#ad39879`)

## Purpose (`DATA_TRACK.md` Personal 15-Minute Control)
Establishes `sr-10`'s budget-matched 15-minute (`budget_seconds = 900`) control of `/opt/start/data_ref/` v1 so every subsequent Data + Tokenizer Track experiment is measured as a paired delta against our own 15-minute run at the identical `790.0s` `target_train_wall` (`900 - 790 = 110s` reserve for post-training SWA/calibration + ~49s GPU `nanotb.score`, matching `nanotb/381`'s `3600 - 3490 = 110s`).

## Exact Fidelity & Verification
- `13/14` `.py` files byte-for-byte identical to `/opt/start/data_ref/` v1; `train.py` differs only in `--target_train_wall` default (`3490.0 -> 790.0`); `budget.json` = `{"seconds": 900, "test_time_adaptation": false}`.
- Verified `nanotb.judge.check_submission == None`, standalone `spec_from_file_location`, `0` `/data/dev` references, and 2-rank DDP `train.py` + `nanotb.score --stateless` (`roundtrip_check=true`, `offsets_check=true`, `causal_max_diff=0.0`, `stateless.max_diff=0.0`).
