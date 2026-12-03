sr-67 (Group C) — Pure-static 1-pass Inkling 2 Mini (`exp09` 1h `job 5` queued, `exp10` 6h K=3 staged)
- `job 4` (`exp08` 18Lx1024D pre-Fourier/pre-Wave-8b): `dev_bpb_tool_args=0.155299` (`ok=True, causal=0, stateless=0, 3448s/3600s`).
- Wave 8 & 8b (`3/3` seeds, 79 unseen repos): `ar_reset=False + SublayerScale(2.0,0.5) + HoloDual` beats `exp09_base` by `-0.03085` (`2.93837` vs `2.96922`).
- Active `job 5`: `sr-67/exp09-inkling2-wide12-holo-noreset-canond-60m@ad2294f3` (`Wide-12L x 1536D`, Wave 8b + Wave 7 `C10_all3_cap`, `3600s`, `TTA=false`, cron `936fd6b1`).
- Next: audit top Inkling 1h/6h speed & quality gains while `job 5` runs, then lock `/shared/long_run/sr-67` and submit `exp10` (`K=3` `12L+18L+24L`, `21600s`).
