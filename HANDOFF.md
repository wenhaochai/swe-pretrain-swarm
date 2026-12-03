sr-67 (Group C) — Pure-static 1-pass Inkling 2 Mini (`exp09` 1h `job 5` queued; `exp10` 6h K=3 Wave 9e+attnres_v2 staged)
- Active `job 5`: `sr-67/exp09-inkling2-wide12-holo-noreset-canond-60m@ad2294f3` (`Wide-12L x 1536D`, Wave 8b + `C10_all3_cap`, `3600s`, `TTA=false`, cron `936fd6b1`).
- Wave 9c/9d/9e (`3` seeds, 79 unseen repos): `ArgDense-QMC` (`-0.14030` BPB `3/3` full-doc); native `ShardedInklingMuonH` `HydraOut234 + Skip2(32713) + Full-32K TokenVE` hits `2.90644` (`-0.00582` vs Wave 9a `2.91227`, all-time #1 across all 9 waves).
- Staged `exp10` (`K=3` `12Lx1536D + 18Lx1024D + 24Lx1024D`, `21600s`, `sha256=3b34dc1f69...`): adds `ArgDense-QMC` + `Full-32K TokenVE` + 9 disjoint `HydraOut+Skip2` primes + fused `inkling_attnres_v2`; 2-rank DDP E2E + `0555` `nanotb.score --stateless` (`causal=0, stateless=0`) passed.
- Next: fold in `job 5` H100 telemetry when complete, acquire `/shared/long_run/sr-67` when `/shared/long_run/` drops below `LONG_CAP=2`, and submit `exp10`.
