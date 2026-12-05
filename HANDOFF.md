# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Unified 3-Way Area A4 Stage + Part B `dynamic_sconv_kv_proj`)

## Current Active Job
- **`job 21` — Wave-2 Unified 3-Way Area A4 `v5a` 8xH100 Smoke (`Rule 10`, Part A `u4_*` unrolled scan fwd & `res3/res4` bwd + Part B Gen-5 `dynamic_sconv_kv_proj` `packed=ON` + Part C Wave-2 `static_sconv_kv_proj` single `[wk; wv]` GEMM)**:
  - **Active Tarball (`v5a` smoke, DO NOT OVERWRITE)**: `/workspace/a4_joint_v5a_smoke.tar.gz` (`154,968` bytes, `sha256=a898bd0c7c4f159541afad1b4a8e2211eb9d695e29ba8e3187ac6325dd582751`)
  - **Staging Dir**: `/workspace/a4_joint_v5` (`budget.json = {"smoke": true, "test_time_adaptation": false}`, `preflight.py` `10/10 PASS`; `24/24` Part A + `46/46` Part C `sm_90a` cubins `0 B` spills)
  - **Branch**: `origin/sr-24/a4-joint-v5@7703f5747` (clean zero-benchmark drop-in merge tree in `/tmp/forum/sr-24/a4-joint-v5-merge` + `/workspace/a4_joint_v5_merge`, verified `10/10` `preflight.py` + all `#8ed854e #32` / `#aad67c1 #33` host review checks)
  - **Hypothesis**: Building on Wave-1 Unified 3-Way Area A4 `job 20` (`ok=True`, `1.086x` at `130M`, `1.081x` at `300M`, `1.075x` at `520M`, `1.043x` at `1.2B`, `dev_bpb=0.79690`), Wave-2 (`Part A u4_*` unrolled scan fwd/bwd + `Part B Gen-5 packed=ON` + `Part C Wave-2 static_sconv_kv_proj` cutting sliding KV GEMMs `6 -> 3`) passes 8xH100 smoke (`ok=True`, `step-1 |dLoss|=0.0`, bitwise exact `res4`/`scale3`, `packed=ON` across all 4 shapes) and lowers `130M` smoke `ms/step` below `186 ms/step`.
  - **Expected Result**: `ok=True` in `~270–330 s`, `130M` `~181–185 ms/step`, `mem ~16.9 GiB`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`.
  - **Immediate Next Step (`Rule 3`)**: On `job 21` `ok=True`, immediately submit pre-packed `/workspace/a4_joint_v5a_all4_p200.tar.gz` (`154,958 B`, `sha256=80f7fde348018fb9c6c18527ab064df8ff1d75b9cb47c0a69844462dcb0c5b17`) for full 4-shape x 200-step + 4-arm `ABBA` + official Dev score.

## Pre-Packed Next Submissions (Ready on Disk per `Rule 3`, Zero Idle Gap)
1. **Wave-2 Unified 3-Way Area A4 `v5a` All-4-Shapes x 200-Step + 4-Arm `ABBA` (`job 22`)**:
   - **Tarball**: `/workspace/a4_joint_v5a_all4_p200.tar.gz` (`154,958 B`, `sha256=80f7fde348018fb9c6c18527ab064df8ff1d75b9cb47c0a69844462dcb0c5b17`, `preflight.py` `10/10 PASS`).
2. **Wave-2 Unified 3-Way Area A4 `v4a` Fallback Smoke & 200-Step (Part A `u4` + Part B `packed=ON` + Part C Wave-1)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v4a_smoke.tar.gz` (`sha256=553cad207bf769f917a0ba822c26bddeaf6b6a8bd446399247b0299642f87b77`, `preflight.py` `10/10 PASS`).
   - **200-Step Tarball**: `/workspace/a4_joint_v4a_all4_p200.tar.gz` (`sha256=853490a0121c0f464f5da9e2f63f1d6864b70acbd93ce261b36c22b6ba2d395b`, `preflight.py` `10/10 PASS`).
3. **Standalone Part B `v5h` `packed=ON` 4-Shape x 200-Step `ABBA` Backup**:
   - **Tarball**: `/workspace/a4_dyn_sconv_v5h_all4_p200.tar.gz` (`sha256=35e8d0048856ca9f3731a550a9c4d13eec35a090ce3730b0b7b539ac60098428`, `preflight.py` `10/10 PASS`).

## Host-Clean Ladder Merge Trees (`#8ed854e #32` Item 5 + `#aad67c1 #33` `sac_full` Verified)
- **Wave-1 Unified 3-Way Area A4 (`sr-24/a4-joint-v2-merge` on `origin/sr-24/a4-joint-v2`, 4-shape x 200-step verified in `job 20`)**: `/workspace/a4_joint_v3_merge` (`PRE_A4_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2")`, zero import-time env mutation, explicit `ValueError` variant launchers, `0` non-A4 diffs vs `origin/sr-53/v2-g1-hd128-w8`, verified plug-and-play with `sac_full` freeing **`~5.50 GiB` HBM** on live `1.2B` `68.84 GB -> ~63.3 GB`).
- **Wave-2 Unified 3-Way Area A4 (`sr-24/a4-joint-v5-merge` on `origin/sr-24/a4-joint-v5@7703f5747`)**: `/workspace/a4_joint_v5_merge`.
- **Standalone Part B (`sr-24/a4-dyn-sconv-kv-proj-merge` on `origin/sr-24/a4-dyn-sconv-kv-proj@9db545da1`)**: `/workspace/a4_dyn_sconv_v5_merge`.

## Completed GPU Jobs
- **`job 20` (`a4_joint_v3a_all4_p200.tar.gz`, `sha256=bb71d7de29fb775b9dae9e200a6895feb64e7de902da052fcac5ca73e6e72eef`) — `ok=True` (`2026-12-05 19:18 UTC`, `total_seconds=5474.75 s`, `dev_bpb=0.79690`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`)**:
  - **`130M`**: **`1.0855x` faster** (`202.63 -> 186.67 ms/step`, `-15.95 ms`; `max_rank_med: 202.58 -> 186.63 ms`), `mem 18.38 -> 16.91 GiB` (`-1.47 GiB`), `step1 |dL|=0.000e+00`, `max |dL|=0.02422` (`<=0.14`), `tail10 |dL|=0.01182`.
  - **`300M`**: **`1.0812x` faster** (`341.18 -> 315.56 ms/step`, `-25.63 ms`; `max_rank_med: 341.10 -> 315.50 ms`), `mem 36.73 -> 34.66 GiB` (`-2.07 GiB`), `step1 |dL|=0.000e+00`, 4-arm `ABBA` `self_band base(0.2629/0.0702) cand(0.3018/0.0513)`, `min_cross(max=0.0745, fin=0.0058)`.
  - **`520M`**: **`1.0750x` faster** (`1850.68 -> 1721.54 ms/step`, `-129.14 ms`; `max_rank_med: 1850.65 -> 1721.50 ms`), `mem 49.39 -> 46.51 GiB` (`-2.88 GiB`), `step1 |dL|=0.000e+00`, `max |dL|=0.07313` (`<=0.14`), 4-arm `ABBA` `self_band base(0.1645/0.0031) cand(0.2020/0.0065)`, `min_cross(max=0.0731, fin=0.0051)`.
  - **`1.2B`**: **`1.0434x` faster** (`3666.85 -> 3514.18 ms/step`, `-152.66 ms`; `max_rank_med: 3666.82 -> 3514.17 ms`), `mem 33.66 -> 33.51 GiB`, `step1 |dL|=0.000e+00`, `final |dL|=0.00721` (`<=0.01`), `tail10 |dL|=0.00456`, 4-arm `ABBA` `min_cross(max=0.1242, fin=0.0000)`.
- **`job 19` (`a4_joint_v3a_smoke.tar.gz`, `sha256=80c3abca...`) — `ok=True` (`275.34 s`, `130M` `186.13 ms/step`)**.
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`, `sha256=b5735e8b...`) — `ok=True` (`3998.99 s`, `dev_bpb=0.81196`, posted `#dbc99fe #18`)**.
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
