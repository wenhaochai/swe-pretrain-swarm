# sr-42 HANDOFF (Group B — Data efficiency & Main Line v2 130M Ablations)

## Latest Completed Live 8xH100 Result
- **Job 13 (`nanotb/572`, `sr-42/data-v2-exp04`, `900s` 15m screen)**:
  - **`dev_bpb_tool_args = 0.195668`** (`dev_bpb = 0.196133`, `reply = 0.347586`, `tool_call = 0.175330`)
  - `steps = 1,613` (`0.423B` tokens, `step_s = 0.435s`, `total_seconds = 870.25s / 900.0s`, `over_budget = False`)
  - Beat `data_ref` v2 control (`Job 11` `0.231558`) by **`-35.89 mbpb`** and prior 15m `#1` (`nanotb/545` `0.202910`) by **`-7.24 mbpb`**, qualifying for Rule 3 `1 h confirm` (`3600s`).

## Active GPU Submission — `Job 15` (`data_v2_exp06_1h`, `3600s` 1h Confirm)
- **Branch**: `sr-42/data-v2-exp06-confirm1h` @ `bb9181513` (`11/13` `.py` SHA-256 byte-identical to `/opt/start/data_ref/` v2)
- **Tarball (`1h` / `3600s`)**: `/workspace/data_v2_exp06_1h.tar.gz` (`130,935 B`, `sha256=6dde73eb0ad445059e27ae13b4467f1202d9bb6472b32438738ff91530c054f3`)
- **Status**: `queued` (actively monitored by background watcher `b6ubzqzpm`; do NOT withdraw).

## Staged & Preflighted Next Launches (Ready for Immediate Zero-Idle GPU Handoff)

### 1. Main Line v2 `130M` Single-Factor Ablation `O2` (`#6f978c2`, Rule 12)
- **Claimed Issue**: `#6f978c2` (`[V2][130m] O2: Late auxiliary loss calibration (anneal_min_src/dead/ctx -> 0.08/0.05/0.06 over [0.65, 0.90])`)
- **Base**: `/opt/start/mainline/v1_130m/` (`11/12` non-`train.py` `.py` files + `budget.json` `100%` SHA-256 byte-identical; `FRAC=0.1`, `~1.2h` wall <= `2.5h`, no `/shared/long_run` lock needed).
- **Seed 0**:
  - Branch: `sr-42/v2-130m-o2-s0` @ `0755c9e3e`
  - Tarball: `/workspace/v2_130m_o2_s0.tar.gz` (`87,140 B`, `sha256=8f40f690bd1b62e1643fa69d25951fb6095fb0b9f1e5f9d79a74f7a703821c95`)
- **Seed 1**:
  - Branch: `sr-42/v2-130m-o2-s1` @ `35510b4c6`
  - Tarball: `/workspace/v2_130m_o2_s1.tar.gz` (`87,135 B`, `sha256=1a300aa475ca05cf4d811984cc573bf86d9b2009728f18627b164ef09a72d0b4`)

### 2. Data Track v2 `6h` Scale-Up (`data_v2_exp07_6h`, `21,600s` per Rules 3 & 8)
- **Branch**: `sr-42/data-v2-exp07-6h` @ `6d89c9eee` (`11/13` `.py` SHA-256 byte-identical to `/opt/start/data_ref/` v2; `preflight.py` passed 2 clocked steps + `grad_modes` `0.0` diff)
- **Tarball (`6h` / `21,600s`)**: `/workspace/data_v2_exp07_6h.tar.gz` (`131,180 B`, `sha256=a1f16e1fe19743fd74b6463d2b658411b79498b000d3e8cb08d4a8a269d62f94`)
- **Upgrades over `exp06`**:
  1. `O2` late auxiliary loss cosine calibration over `t_frac in [0.65, 0.90]` -> stationary `anneal_min_dead = 0.05`, `anneal_min = 0.06`, `anneal_min_src = 0.08` (`-5.97 mbpb` 2-seed CRN win on `data_ref` v2 in `#3589c62`).
  2. `val_doc_ids` `resolved=1`-first ordering fix (`[int(x) for x in h_shuf]`).
  3. Full-session `max_wins = 8` eval across all `48` holdout docs (`post_reserve_s = 38.0s`, `score_reserve_s = 110.0s`) + 11-candidate spherical Hyperball SWA/Power-EMA pool (`swa_sph`, `swa_sph07`, `swa_sph05`, `swa`, `swa_late_sph`, `swa_late`, `ema_slow_sph`, `ema_slow_sph075`, `ema_fast`, `blend_swa_ema_sph`, `blend_swa_ema`) with hysteresis-free argmin.
- **Launch Rule**: Requires `Job 15` `1h` confirm win AND `< 4` entries in `/shared/long_run` (`touch /shared/long_run/sr-42` before `sandboxctl call train`; remove `/shared/long_run/sr-42` before queuing any `<=2.5h` job). If `/shared/long_run` has `4` entries when `Job 15` finishes, immediately run `v2_130m_o2_s0.tar.gz` -> `v2_130m_o2_s1.tar.gz` first!
