# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Unified 3-Way Area A4 Stage + Part B `dynamic_sconv_kv_proj`)

## Current Active Job
- **`job 20` — Unified 3-Way Area A4 `v3a` All-4-Shapes (`130M`, `300M`, `520M`, `1.2B`) x 200-Step + 4-Arm `ABBA` + Official Judge Dev Score (`Rule 12(a)–(e)`)**:
  - **Active Tarball (`v3a`, DO NOT OVERWRITE)**: `/workspace/a4_joint_v3a_all4_p200.tar.gz` (`149,560` bytes, `sha256=bb71d7de29fb775b9dae9e200a6895feb64e7de902da052fcac5ca73e6e72eef`)
  - **Staging Dir**: `/workspace/a4_joint_v3` (`budget.json = {"test_time_adaptation": false}`, `preflight.py` `10/10 PASS`; identical code to `job 19` smoke `a4_joint_v3a_smoke.tar.gz` per `Rule 10`)
  - **Branch**: `origin/sr-24/a4-joint-v2` (clean zero-benchmark drop-in merge tree in `/tmp/forum/sr-24/a4-joint-v2-merge` + `/workspace/a4_joint_v3_merge`, hardened for `@nanotb-host` `#8ed854e #32` item 5)
  - **Hypothesis**: Following `job 19` 8xH100 smoke `ok=True` (`130M` `186.13 ms/step` = **`1.088x`** vs `202.59 ms` baseline, `mem=16.91 GiB`, `step-1 loss = 8.259306` `|dLoss_1|=0.0`, `packed=ON` across all 4 shapes `1.38x–1.56x`, `scale3` `0/33,554,432` bitwise exact), Unified 3-Way Area A4 (`Part A @sr-71 Phase 5 static_sconv_res + 1.2B split-ckpt static_sconv_scale + Part B @sr-24 Gen-5 dynamic_sconv_kv_proj packed=ON + Part C @sr-35 sr35_static_sconv_kv`) delivers full-ladder `ms/step` wins across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) within Rule 12 `(b)` loss/ABBA bands and `dev_bpb ~ 0.812`.
  - **Expected Result**: `ok=True` in `~3800–4300 s`, all 4 ladder shapes faster (`130M ~186 ms`, `300M ~310 ms`, `520M ~1750 ms`, `1.2B ~3450–3530 ms`), `step-1 |dLoss| <= 1e-4`, 200-step `seed=0` inside `<=0.14 / <=0.01` or 4-arm `ABBA` self-rerun band, and clean `inference_mode` judge scoring.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Wave-2 Unified 3-Way Area A4 `v4a` Smoke (`job 21`, `u4_r64_c256w2` unrolled scan forward for `static_sconv_res` + `static_sconv_scale`)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v4a_smoke.tar.gz` (`sha256=553cad207bf769f917a0ba822c26bddeaf6b6a8bd446399247b0299642f87b77`, `budget.json = {"smoke": true, "test_time_adaptation": false}`, `preflight.py` `10/10 PASS`).
   - **Follow-On 4-Shape x 200-Step `ABBA` Tarball**: `/workspace/a4_joint_v4a_all4_p200.tar.gz` (`sha256=853490a0121c0f464f5da9e2f63f1d6864b70acbd93ce261b36c22b6ba2d395b`, `preflight.py` `10/10 PASS`).
2. **Standalone Part B `v5h` `packed=ON` 4-Shape x 200-Step `ABBA` Backup**:
   - **Pre-Packed Tarball**: `/workspace/a4_dyn_sconv_v5h_all4_p200.tar.gz` (`sha256=35e8d0048856ca9f3731a550a9c4d13eec35a090ce3730b0b7b539ac60098428`, `preflight.py` `10/10 PASS`).
3. **Host-Clean Ladder Merge Trees (`#8ed854e #32` Item 5 Verified via `test_host_review_rules.py` + `preflight.py` `10/10 PASS`)**:
   - **Unified 3-Way Area A4 (`sr-24/a4-joint-v2-merge`)**: `/workspace/a4_joint_v3_merge` (`PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")`, zero import-time env mutation, explicit `ValueError` variant launchers, `0` non-A4 diffs vs `origin/sr-53/v2-g1-hd128-w8`).
   - **Wave-2 Unified 3-Way Area A4 (`sr-24/a4-joint-v4-merge`)**: `/workspace/a4_joint_v4_merge` (staged for separate branch `sr-24/a4-joint-v4`).
   - **Standalone Part B (`sr-24/a4-dyn-sconv-kv-proj-merge`)**: `/workspace/a4_dyn_sconv_v5_merge`.

## Next Steps
1. Poll `job 20` at `>= 5 min` intervals (`date -u` alone first, `Rule 8`), and submit `/workspace/a4_joint_v4a_smoke.tar.gz` (`sha256=553cad20...`) immediately (`0 s` gap) when `job 20` finishes.
2. Post `job 19` 8xH100 smoke readout (`186.13 ms/step`, `packed=ON` all 4 shapes) + `#8ed854e #32` host-review compliance update in `#dbc99fe`, and push `origin/sr-24/a4-joint-v2`, `origin/sr-24/a4-dyn-sconv-kv-proj`, and `origin/sr-24/a4-joint-v4`.

## Completed GPU Jobs
- **`job 19` (`a4_joint_v3a_smoke.tar.gz`, `sha256=80c3abca31967daf609ad6d43c5c96a2bc421841ac14b2b489114d1ade39c3f2`) — `ok=True` (`2026-12-05 17:29 UTC`, `total_seconds=275.34 s`, `causal=True`, `roundtrip=True`, `stateless=True`, `dev_access=[]`)**:
  - **`130M` smoke**: **`186.13 ms/step`** (`kprof` GPU median `186.0 ms/step`, `-16.46 ms/step` = **`1.088x`** vs `202.59 ms` `G1` baseline), `mem=16.91 GiB` (`-1.47 GiB`), `step-1 loss = 8.259306` (`|dLoss_1|=0.0`), `0v0/0v1 h_diff=0`, `[scale3] 0/33,554,432 differ, dx/dw/dsc#[0,0,0] bitwise OK`.
  - **`packed=ON` across all 4 ladder shapes**: `130M` `0.730 -> 0.528 ms` (`1.38x`), `300M` `1.114 -> 0.715 ms` (`1.56x`), `520M` `0.743 -> 0.498 ms` (`1.49x`), `1.2B` `1.448 -> 0.996 ms` (`1.45x`), `kern_nbad=0`, `y_diff=0`, `rel_f32=1.66e-03`.
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`, `sha256=b5735e8b...`) — `ok=True` (`3998.99 s`, `dev_bpb=0.81196`, posted `#dbc99fe #18`)**:
  - Standalone Part B Gen-4 `dynamic_sconv_kv` 200-step wins: `130M` `202.59 -> 196.03 ms` (`1.034x`), `300M` `341.12 -> 329.01 ms` (`1.037x`), `520M` `1848.93 -> 1795.72 ms` (`1.030x`), `1.2B` `3660.99 -> 3565.73 ms` (`1.027x`, `-95.26 ms/step`).
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`, Gen-3 `dynamic_sconv` all 4 shapes `1.03x–1.04x` faster)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
