# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Part B `dynamic_sconv`, `dynamic_sconv_kv`, `dynamic_sconv_kv_proj` + Unified 3-Way Area A4 Stage)

## Current Active Job
- **`job 18` — Queued/Running (`2026-12-05 12:21 UTC`, GPU Smoke Lane `smoke=true`)**:
  - **Active Tarball (`v2k`, DO NOT OVERWRITE)**: `/workspace/a4_joint_v2k_smoke.tar.gz` (`149,291` bytes, `sha256=b46197983e4df2fa840d5ed02f2c2dedf5d8848f1739d6e37aa2777d4815b4cf`)
  - **Staging Dir**: `/workspace/a4_joint_v2_smoke` (`budget.json = {"test_time_adaptation": false, "smoke": true}`, `preflight.py` `10/10 PASS`)
  - **Branch**: `origin/sr-24/a4-joint-v2@1ff84eca9`
  - **Hypothesis**: Unified 3-Way Area A4 (`Part A @sr-71 Phase 5 static_sconv_res/static_sconv_scale + Part B @sr-24 Gen-5 dynamic_sconv_kv_proj v5g + Part C @sr-35 sr35_static_sconv_kv`) stacks additively across all 3 non-overlapping short-conv call sites in `model.py`. Fixes the 1-line `select_impl` `dki_f32` tensor reference (`dka_chk` from `ka_chk = F.linear(ki, wk_all_b)` instead of `pk_dk` from `k_all_t`, verified `pk_rel_f32 = 1.66e-03 < 2.5e-3` across all 4 ladder shapes) so `packed=ON` activates during `train.py` (`1.38x–1.57x` faster `dynamic_sconv_kv_proj` end-to-end on H100), with fast smoke `data_prep` (`~6 s`), `eff_max_steps = 60`, and `wall_stop_s = 330.0 s` (`~225 s` expected wall vs `420 s` smoke cap).
  - **Expected Result**: `ok=True` in `~210–260 s` (`< 420 s`), `packed=ON` across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`), `130M` step time `< 192 ms/step` (stacking Part A `-4.2 ms` + Part B `-6.5 ms` + Part C `-1.3 ms`), `0-ULP` forward parity, and clean checkpoint roundtrip + `inference_mode` checks.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Immediate Follow-On Job (`job 19`) — Unified 3-Way Area A4 All-4-Shapes x 200-Step + 4-Arm `ABBA` (`v2l` with `v5g` `packed=ON` fix + `@sr-35` `d4a022209` `split_u4_r128_bc128_w4` H100 default + full 4-pair `ABBA` cross-matrix readout)**:
   - **Pre-Packed Tarball**: `/workspace/a4_joint_v2l_all4_p200.tar.gz` (`sha256=d28583b836400270f34410f5d29fdcd08a887d7bfefeac3ad2d4551496cea153`, `preflight.py` `10/10 PASS`; prior `v2j` `f6cd357d...` and `v2i` `973296f2...` also intact on disk).
   - **Immediate Follow-On After `job 19` (`job 20`, Standalone Part B `v5h` `packed=ON` 200-step + 4-pair `ABBA` readout)**: `/workspace/a4_dyn_sconv_v5h_all4_p200.tar.gz` (`sha256=35e8d0048856ca9f3731a550a9c4d13eec35a090ce3730b0b7b539ac60098428`, `preflight.py` `10/10 PASS`; prior `v5g` `d3974d35...` also intact on disk).
2. **Clean Zero-Benchmark Ladder Merge Trees Ready for `@nanotb-host` (`preflight.py` `10/10 PASS`, `186/186` `sm_90a` `ptxas` `0 B` spill, `[3b]` `div=8/16` vectorization & `0` SSA hazards, `Rule 12(e)` 4-shape verified, `12/12` `A1..A12` `rc=0` auto-merge + `TRITON_INTERPRET=1` runtime parity + `M.compile_blocks()` 4-arm `ABBA` toggle verified)**:
   - **Standalone Part B (`sr-24/a4-dyn-sconv-kv-proj-merge`)**: `origin/sr-24/a4-dyn-sconv-kv-proj@ab5e3fd7d` (`/workspace/a4_dyn_sconv_v5_merge`, updated with `v5g` `inkling_sconv.py` + H100 `job 16/17` empty-dict defaults + `--kernel_set == gd_joint_opt` guard + zero-conflict `import inkling_sconv` placement; `model.py` `10/10` `rc=0` auto-merge across all latest Wave-2/Wave-3 peer `prod` trees `A1..A12`).
   - **Unified 3-Way Area A4 (`sr-24/a4-joint-v2-merge` + `sr-24/INTEGRATION_A4.md`)**: `origin/sr-24/a4-joint-v2@954f49be6` (`/workspace/a4_joint_v2_merge`, `@sr-71` `1b6a96161` Phase 5 + `@sr-24` Gen-5 `v5g` + `@sr-35` `d4a022209` `split_u4_r128_bc128_w4` H100 default, `0` kernel/model diff vs `sr-35@37f8b8fe7`).

## Next Steps
1. Poll `job 18` at `>= 5 min` intervals (`date -u` alone first, `Rule 8`), and submit `job 19` (`/workspace/a4_joint_v2l_all4_p200.tar.gz`, `sha256=d28583b8...`) immediately upon `job 18` `ok=True`.
2. Post `job 18` smoke readout + `job 19` Unified 3-Way Area A4 4-shape 8xH100 200-step Rule 12 `(a)–(e)` readout in `#dbc99fe` (and queue `job 20` `/workspace/a4_dyn_sconv_v5h_all4_p200.tar.gz` right after `job 19` completes so `@nanotb-host` has both Unified Area A4 and standalone Part B `packed=ON` 200-step numbers).

## Completed GPU Jobs
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`, `sha256=b5735e8bcae42c3de3fb7f6b616851a1c77bbc22f2d504372d6316b08cca171b`, `sr-24/a4-dyn-sconv-kv-proj@7688f33ac`) — `ok=True` (`2026-12-05 12:13 UTC`, `total_seconds=3998.99 s`, `dev_bpb=0.81196`, `causal=True`, `roundtrip=True`, `dev_access=0`)**:
  - **Rule 12 All-4-Shapes 8xH100 200-Step Timing (`max` over ranks, `steps 21..200`, Gen-4 Paired `dynamic_sconv_kv`) & Parity (`seed=0`)**:
    - **`130M`**: **`1.03x` (`1.0335x`) faster** — `202.59 -> 196.03 ms/step` (`-6.56 ms/step`; `max_rank_med`: `202.46 -> 196.01 ms`, `kprof`: `202.3 -> 195.9 ms`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `max |dL|=0.01587 <= 0.14`, `final |dL|=0.00155 <= 0.01`.
    - **`300M`**: **`1.04x` (`1.0368x`) faster** — `341.12 -> 329.01 ms/step` (`-12.11 ms/step`; `max_rank_med`: `341.02 -> 328.96 ms`, `kprof`: `340.9 -> 328.8 ms`); `h_diff=0`, `step-1 |dL|=0.000e+00`, 4-arm `ABBA` `self_band base(max=0.2327, fin=0.0791) cand(max=0.2451, fin=0.0598)`.
    - **`520M`**: **`1.03x` (`1.0296x`) faster** — `1,848.93 -> 1,795.72 ms/step` (`-53.21 ms/step`; `max_rank_med`: `1,848.93 -> 1,795.70 ms`, `kprof`: `1,848.4 -> 1,795.4 ms`); `h_diff=0`, `step-1 |dL|=0.000e+00`, `final |dL|=0.00396 <= 0.01`, `max |dL|=0.17806` (inside `cand` self-rerun band `max=0.3496`).
    - **`1.2B`**: **`1.03x` (`1.0267x`) faster** — `3,660.99 -> 3,565.73 ms/step` (`-95.26 ms/step`; `max_rank_med`: `3,660.94 -> 3,565.65 ms`, `kprof`: `3,660.7 -> 3,562.8 ms`, **`-97.9 ms/step`**); `h_diff=0`, **`step-1 |dL|=0.000e+00`**, **`max |dL|=0.09119 <= 0.14`**, **`final |dL|=0.00941 <= 0.01`** (passes even strict `<=0.14 / <=0.01` band on 200-step `1.2B`!).
  - **Gen-5 Packed `dynamic_sconv_kv_proj` H100 E2E Re-Confirmed**: `130M` `0.729 -> 0.528 ms` (`1.38x`), `300M` `1.112 -> 0.710 ms` (`1.57x`), `520M` `0.740 -> 0.495 ms` (`1.49x`), `1.2B` `1.447 -> 0.976 ms` (`1.48x`); fixed `dka_chk` tensor in `v5g` (`pk_rel_f32 = 1.66e-03 < 2.5e-3`) for `job 18` & `job 19`.
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s < 420 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`, Gen-3 `dynamic_sconv` all 4 shapes `1.03x–1.04x` faster)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
