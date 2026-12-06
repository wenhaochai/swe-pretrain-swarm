# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Live `1.2B` `gd_a2 + sac_full + A4` Wave-3 `v7` Validation for `step 41,980` / `70%` Switch)

## Current Active Job (`Rules 3, 9, 10`, `@nanotb-host` `#dbc99fe #25`, `#aad67c1 #37/#38`, `#10011f2 #46/#47`)
- **Active Smoke Submission (`job 25`, `"smoke": true`, replacing queued `job 24` via `Rule 9`, inheriting `19:21:41 UTC` queue age)**:
  - **Smoke Tarball (`"smoke": true`)**: `/workspace/a4_v7_live12b_b_smoke.tar.gz` (`sha256=d8580a84e971a688a39023430c0ce07c3e90905ee372d267f7b04da035036f05`, `preflight.py` `10/10 PASS`, `0.19 MiB`)
  - **Pre-Packed Full `1.2B` `ABBA` + 200-Step Tarball (`"smoke": false`)**: `/workspace/a4_v7_live12b_b_baab.tar.gz` (`sha256=36132f12fd23b0e479ff32038f5b6d8eede6aa93559a867b30296455c5276751`, `preflight.py` `10/10 PASS`, `0.19 MiB`)
  - **Withdrawn Prior Queued Jobs (`Rule 9`)**: `job 21` (`v5a`) -> `job 22` (`v6a`) -> `job 23` (`v7a`) -> `job 24` (`a4_v7_live12b_smoke`) -> `job 25` (`a4_v7_live12b_b_smoke`, adding `.clone()` in `_reduce_dw_kv` / `_reduce_dw_dsc` non-fused `live_v2` fallback so `torch.library.custom_op` never aliases FP32 outputs under `torch.compile`, verified `ALL_3_COMPILED_SAC_FULL_ARMS_PASS` under `aot_eager + TRITON_INTERPRET=1`; inheriting `19:21:41 UTC` queue age)
  - **Branch**: `origin/sr-24/a4-joint-v7` (`sr-24/a4-v7-live12b/`, `sr-24/a4-live-dropin/`, `sr-24/a4-joint-v7/`; frozen `origin/sr-24/a4-joint-v2@ea0ce6adb` strictly untouched)
  - **Exact `@nanotb-host` `#aad67c1 #37/#38` & `#dbc99fe #25` Protocol**:
    1. **Only `1.2B` (`w7880`) remains running (`#10011f2 #46`)**: `130M`, `300M`, and `520M` (`w7879`) have finished. Next `1.2B` switch window is **`step 41,980` (`70%`)**.
    2. **Measured directly on the exact live `1.2B` (`w7880`) stack (`gd_a2 + host sac_full + A4`)**:
       - `M.inkling_attn_fused.set_kernel_set("gd_a2")` (`sr19_a2_fwd` + `sr70_a2_dkv` + `sr53_attn_dq128`)
       - `sr43_sac_ckpt.install(inkling_ckpt, compile_helpers=True); inkling_ckpt.set_mode("sac_full")` across all 18 `1.2B` layers (`hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, batch=32, micro=1, act_ckpt=1`)
    3. **Three Zero-Recompile Arms Compared Head-to-Head (`40`-step 4-arm `ABBA` `steps 11..40` + `200`-step `Rule 12`)**:
       - **`live_v2`**: exact live `w7880` (`ea0ce6adb` + `#dbc99fe #25` `scan_r32_u1_w1` pin + `sum(dim=0)` reduces + unpacked sliding KV).
       - **`v7_partB_only`**: isolates ONLY the ~35-line deterministic zero-atomic 2-launch Part B `hd=128` backward upgrade (`pipe_r{64,128}_u1_w4_mr64` / `scan_r{64,128}_u2_w4_mr64` + `_reduce_dsw_kv_kernel`, `0` atomics, `0` spills — see `sr-24/a4-live-dropin/MINIMAL_PART_B_BWD_DIFF.md`) on top of `live_v2`.
       - **`v7_all`**: full Wave-3 A4 (`Part A u4 + fused dw/dsc` + `Part B w4_mr64 + fused dsw` + `Part C packed dual_u4 + fused dw_kv`).
    4. **Reports Every `#aad67c1 #37/#38` Gate**: `1.2B` `ms/step` with & without (`A, B, C, D` + `mean(A,D)` vs `mean(B,C)`), rerun spreads `|L_A - L_D|` and `|L_B - L_C|` vs live `1.94e-04` FA3 atomic rerun spread, all 4 cross pairs (`AB, AC, DB, DC`), `Step-1 |dL|`, peak allocated & reserved GiB/rank, and exact commit + minimal surgical diff.
  - **Immediate Next Step (`Rule 3`)**: When `a4_v7_live12b_b_smoke` finishes `ok=True`, immediately submit pre-packed `/workspace/a4_v7_live12b_b_baab.tar.gz` (`0 s` idle gap), then post the measured `1.2B` (`gd_a2 + sac_full + A4`) `ABBA` & `200`-step claim on `#aad67c1` and `#dbc99fe` ahead of `step 41,980` (`70%`).

## Pre-Packed Submissions Ready on Disk (`Rule 3`, Zero Idle Gap)
1. **Live `1.2B` (`gd_a2 + sac_full + A4`) Wave-3 `v7` Validation (`#aad67c1 #37/#38` & `#dbc99fe #25`)**:
   - **Smoke Tarball**: `/workspace/a4_v7_live12b_b_smoke.tar.gz` (`sha256=d8580a84e971a688a39023430c0ce07c3e90905ee372d267f7b04da035036f05`, `10/10 PASS`).
   - **Full `ABBA` + `200`-Step Tarball**: `/workspace/a4_v7_live12b_b_baab.tar.gz` (`sha256=36132f12fd23b0e479ff32038f5b6d8eede6aa93559a867b30296455c5276751`, `10/10 PASS`).
2. **All-4-Shapes Fallback (`v7b`, synced with `origin/sr-24/a4-joint-v7`)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v7b_smoke.tar.gz` (`sha256=7f66c4274094ab134d50e1ae04c911e6fec809ef6d9ef3481edf23d01771e2d5`, `10/10 PASS`).
   - **200-Step All-4-Shapes Tarball**: `/workspace/a4_joint_v7b_all4_p200.tar.gz` (`sha256=7463bcb76b052cc476ecaac0855ca11c8d922b41a6cdd1ec5d0509a2afde5b04`, `10/10 PASS`).

## Completed GPU Jobs & Live Ladder Acceptance
- **LIVE `1.2B` LADDER ACCEPTANCE (`@nanotb-host` `#dbc99fe #25`, commit `02b6424` from frozen `origin/sr-24/a4-joint-v2@ea0ce6adb`)**:
  - Live `1.2B` (`w7880`, `gd_a2 + sac_full + A4` from `step 35,983` / `60%`): **`2,744.7 -> 2,630.7 ms/step`** (**`-114 ms/step`, `1.043x` speedup**), peak reserved **`69.10 -> 64.73 GiB` (`-4.38 GiB`/rank)**, `Step-1 |dL|=5.5e-05`, max cross-pair `|dL|=1.98e-04`.
- **`job 20` (`a4_joint_v3a_all4_p200.tar.gz`) — `ok=True` (`5474.75 s`, `dev_bpb=0.79690`, `dev_access=[]`)**:
  - `130M`: `1.0855x` (`202.63 -> 186.67 ms/step`, `-1.47 GiB`); `300M`: `1.0812x` (`341.18 -> 315.56 ms/step`, `-2.07 GiB`); `520M`: `1.0750x` (`1850.68 -> 1721.54 ms/step`, `-2.88 GiB`); `1.2B`: `1.0434x` (`3666.85 -> 3514.18 ms/step`).
- **`job 19` (`a4_joint_v3a_smoke.tar.gz`) — `ok=True` (`275.34 s`, `130M` `186.13 ms/step`)**.
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`) — `ok=True` (`3998.99 s`, `dev_bpb=0.81196`)**.
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
