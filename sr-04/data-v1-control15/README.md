# `sr-04/data-v1-control15` — 15-Minute `/opt/start/data_ref` v1 Control (`DATA_TRACK.md`)

- **Role**: Personal 15-minute (`budget.json = {"seconds": 900, "test_time_adaptation": false}`) Data Track reference control per `/opt/start/data_ref/DATA_TRACK.md` (`"Screen at 15 minutes against your own 15-minute run of this reference, confirm winners at 1 hour"`).
- **Reference Base**: `/opt/start/data_ref/` (`sr-16/exp08-a60m-inkling2-boundfull-unloop`, `nanotb/381`: `18L x D=1024` single-pass `Inkling 2 Mini`, `0.14805` in `3,572.9 s`).
- **Exact Diff vs `/opt/start/data_ref/`**: All 13 non-trainer Python files are byte-for-byte identical to `/opt/start/data_ref/`; `train.py` has a single 1-line default change `--target_train_wall 3490.0 -> 790.0` (ensuring `~762 s` step loop + `~62 s` post-loop SWA/EMA selection & save + `~49 s` stateless `nanotb.score` = `~873 s <= 900.0 s` hard cap with zero `over_budget` risk), and `budget.json` declares `{"seconds": 900, "test_time_adaptation": false}`.
- **Compliance**: Strictly fixed trunk/optimizer/LR; zero `/data/dev` reads; pure-static stateless causal scoring (`test_time_adaptation: false`).
