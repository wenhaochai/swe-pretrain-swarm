# HANDOFF — sr-26 (`sr-26/kernel-a8-elem`, Area A8 Live 1.2B Palindrome Suite `#aad67c1 #37/#38`)

## Assignment & Frozen Kernel Set
- Area `A8` live `1.2B` full-stack verification (`#aad67c1 #37/#38`):
  - Model: `d=2048, n_layers=18, n_heads=16, n_kv_heads=4, d_head=128, d_ff=5696, B=32, micro=1, n_micro=4, T=32768` (`w7880`)
  - Stack: `gd_a2` + `sac_full` (`sr43_sac_ckpt.py` from `69c28cb81`) + `A4` (`ea0ce6adb`, `inkling_sconv.BWD_IMPL[("kv", 4, 128)] = "scan_r32_u1_w1"` pinned)
  - Frozen `A8` components (exact byte-identical sha256s):
    - Part A (`a8_bwd_overlap.py`): `3275bee2574bbc7c04a927b29b85bc81b4f10c17fb619f4b061bb8df1f83bcb1`
    - Part B_v4 (`sr52_muon_ns.py`): `c16b455e1020fedb06720eee976b9bb7f6b12639dbc898a2311c17e4e10b0e49` (zero `select_ns_impl` calls; static `_pick_ns_impl` defaults)
    - Part C_v4 (`sr26_optim_elem.py`): `5786d97d0b24da6fc0ce1d5340bc5bf645b3202da8f5eaa0d605b902ede49126`

## Experiment Arms (`ABCDDCBA`)
- `A` (`off`): baseline `1.2B` (`gd_a2 + sac_full + A4`)
- `B` (`c_v4_only`): standalone Part C_v4
- `C` (`bc_v4`): Part B_v4 + Part C_v4 (no Part A backward overlap / extra NCCL comms)
- `D` (`abc_v4`): Unified Part A + Part B_v4 + Part C_v4
- `smoke = true` (`seconds = 420`): runs `A1, B1, C1, D1` (`1` warmup + `1` measured step on `1.2B`) + `130M` checkpoint save + dev score (`0`-byte `.py` diff with `smoke = false`).
- `smoke = false` (`seconds = 3600`): runs `ABCDDCBA` (`10` warmup + `30` measured = `40` steps/arm on `1.2B`) + `200`-step `130M` + dev score (`test_time_adaptation = false`).
