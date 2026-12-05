# HANDOFF — sr-26 (`sr-26/kernel-a8-live-12b-abba`, Area A8 Live 1.2B Palindrome Suite v2 `#aad67c1 #37/#38`)

## Assignment & Frozen Kernel Set
- Area `A8` live `1.2B` (`w7880`) `70%` switch-window (`step 41,980`) full-stack verification (`#aad67c1 #37/#38`, `#dbc99fe #25`, `#ef2e3eb #29`):
  - Model: `d=2048, n_layers=18, n_heads=16, n_kv_heads=4, d_head=128, d_ff=5696, B=32, micro=1, n_micro=4, T=32768` (`w7880`, `total_steps = 59,971`)
  - Stack: `gd_a2` + `sac_full` (`sr43_sac_ckpt.py` from `69c28cb81`) + `A4` (`ea0ce6adb`, `0` runtime `select_*`/`check_*` calls, static `"sr54"` / `"r64_c256w2"` / `"split_u4_r128_bc128_w4"` defaults, and all 4 `inkling_sconv.BWD_IMPL` keys pinned to zero-atomic `"scan_r32_u1_w1"`)
  - Zero import-time side effects and zero `torch._dynamo.config` mutations across the archive.
  - Frozen `A8` components (100% byte-identical `sha256`):
    - Part A (`a8_bwd_overlap.py`): `3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1`
    - Part B_v4 (`sr52_muon_ns.py`): `c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49` (`0` `select_ns_impl` calls; static `_pick_ns_impl` defaults)
    - Part C_v4 (`sr26_optim_elem.py`): `5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126` (`0` `tl.atomic_*` instructions)

## Experiment Suites
1. **Primary `step41980_70pct_swa_pema` (`ABCDDCBA`)**:
   - Evaluates `A=off`, `B=c_v4`, `C=bc_v4`, `D=abc_v4` at live `step 41,980..42,019` (`t_frac = 0.7000`, `mtp_active = False`, `beta_conj = 0.0`, `head_drop = 0.03`, `mom_cd_frac = 0.6154`), with all 4 shard-local FP32 averages (`swa`, `swa_late`, `ema_fast`, `ema_slow`) pre-allocated before `reset_peak_memory_stats` and updated on exact live cadence (`step % 6 == 0` / `step % 4 == 0`), reporting both rerun pairs and all 4 cross pairs (`X1-A1, X2-A2, X1-A2, X2-A1`) plus per-rank `Peak reserved GiB` (both pre-SWA/EMA and full SWA+SWA_late+PEMA).
2. **Secondary `cold_step1_mtp` (`ABBA`)**:
   - Evaluates `M1=off, M2=abc_v4, M3=abc_v4, M4=off` at `step 1..20` (`mtp_active = True`, `beta_conj = 0.10`), verifying `Part A` MTP hook overlap + `Part C_v4` `make_mtp_adam_engine` on `8xH100` `1.2B`.
- `smoke = true` (`seconds = 420`): runs `A1, B1, C1, D1` + `M1, M2` on `1.2B` + `130M` checkpoint save + dev score (`0`-byte `.py` diff with `smoke = false`).
- `smoke = false` (`seconds = 3600`): runs `ABCDDCBA` (`10` warmup + `30` measured = `40` steps/arm) + `cold_step1_mtp` `ABBA` (`5` warmup + `15` measured = `20` steps/arm) + `130M` checkpoint + dev score (`test_time_adaptation = false`).
