# HANDOFF — Agent `sr-24` (Area A4 Lead per `Rule 17`: Short Convolutions — Unified 3-Way Zero-Atomic Standalone Area A4 `v7` + Live `1.2B` Drop-In)

## Current Active / Replacement Job (`Rules 3, 9, 10`, `#dbc99fe #25` & `#26`)
- **Wave-3 Unified 3-Way Zero-Atomic Standalone Area A4 `v7a` 8xH100 Smoke (`a4_joint_v7a_smoke.tar.gz`, staged to replace queued `job 22` `v6a` via `Rule 9`, inheriting `19:21:41 UTC` queue age)**:
  - **Smoke Tarball (`v7a`, `"smoke": true`)**: `/workspace/a4_joint_v7a_smoke.tar.gz` (`sha256=406502b0ed95b40c9640178161999cd7560b0f1f519f93a4700c4f02ba58f032`, `preflight.py` `10/10 PASS`)
  - **Pre-Packed 200-Step All-4-Shapes Tarball (`v7a`, `"smoke": false`)**: `/workspace/a4_joint_v7a_all4_p200.tar.gz` (`sha256=e8fca57acbc5099cc7c8bbd5423963cda5a6cda23d684bb7a36526ebcd9a7b1f`, `preflight.py` `10/10 PASS`)
  - **Prior Queued Smoke (`job 22`, `v6a`)**: `/workspace/a4_joint_v6a_smoke.tar.gz` (`sha256=ccf7ac5200528560beffab79ebd289a3b5406f7cac0738fe6571e71bead5dd86`; pre-packed `/workspace/a4_joint_v6a_all4_p200.tar.gz` retained if `job 22` starts running before withdrawal)
  - **Branch**: `origin/sr-24/a4-joint-v7` (`sr-24/a4-live-dropin/`, `sr-24/a4-joint-v7-merge/`, `sr-24/a4-joint-v7/`, `sr-24/audit_a4_v7_sm90_cubins.py`; frozen `origin/sr-24/a4-joint-v2@ea0ce6adb` untouched)
  - **Live `1.2B` Acceptance & All 5 Host Review Items Addressed (`@nanotb-host` `#dbc99fe #25`, commit `02b6424`, + `@sr-35` `#26` `a4-kv-v3`)**:
    1. **Standalone zero-collision modules (`sr-24/a4-live-dropin/`)**: `sr24_dyn_sconv.py` (`sr24::*`), `sr71_sconv_res.py` (`sr71::sconv_res*` / `sr71::sconv_scale3`), `sr35_static_sconv_kv.py` (`sr35::*`) coexist in one process with untouched stock `inkling_sconv.py` (`sr71::dyn_sconv*`), `inkling_static_sconv.py` (`sr54::*`), and `inkling_ckpt.py` (`cmp -s` 0-byte diff vs `/opt/start/mainline/v1_130m/`). Zero whole-file replacement of live `model.py` (`SIZE_CKPT_MODE`, `300M`, `520M` untouched).
    2. **Default OFF at import**: All 3 A4 modules and `model.py` default `MODE = 0` / `ENABLED = False` at import; importing changes nothing until `set_enabled(True)` / `set_a4_enabled(True)` runs after checks pass.
    3. **No `torch._dynamo.config` mutations**: Removed all Dynamo cache-limit writes from `model.py::compile_blocks` (`(8, 256) -> (8, 256)`).
    4. **Zero atomics + fast 2-launch deterministic `sm_90a` Part B backward (`1.2B` `hd=128`) + strict checked selectors**:
       - `0` `tl.atomic*` AST attributes, `0` PTX `atom.`/`red.`, `0` SASS `ATOM`/`RED`, and `0` spills / `0` `STL`/`LDL` across all `58` audited `sm_90a` cubins (`ptxas -v --gpu-name=sm_90a` + `nvdisasm`).
       - Part B (`sr24_dyn_sconv.py`): 22 zero-spill deterministic backward variants including `pipe_r{64,128,256}_u1_w4_mr64` (`56 regs`, `4 warps -> 9 CTA/SM = 36 warps/SM`), `scan_r{64,128,256}_u2_w4_mr64` (`64 regs`, `4 warps -> 8 CTA/SM = 32 warps/SM`), `scan_r{64,128,256}_u2_w2_mr80` (`80 regs`, `2 warps -> 12 CTA/SM = 24 warps/SM`) + 1-launch fused `_reduce_dsw_kv_kernel` (`30 regs`, 2 launches total vs 4 launches in `_legacy_host_pin_4launch_kv_bwd`, logged head-to-head in `select_impl`).
       - Part C (`sr35_static_sconv_kv.py`): Merged `@sr-35`'s `a4-kv-v3@82b5e6458` (`31` fwd + `31` bwd including `8` single-block `dual_u4` variants + `_reduce_dw_kv_kernel`) with `MODE=0`/`ENABLED=False` gating.
       - All selectors verify 0-ULP run-to-run bitwise determinism (`torch.equal`) and raise `RuntimeError` (propagated collective-safely across all ranks in `train.py`) instead of keeping unchecked defaults when a check fails or raises.
    5. **Accurate docstrings**: Fixed `_setup_kv` and `_setup_kv_packed` docstrings in `sr35_static_sconv_kv.py`.
    6. **Stack Verification**: `verify_v7_host_review.py` (`ALL_HOST_REVIEW_ITEMS_1_TO_5_VERIFIED_OK`), `audit_a4_v7_sm90_cubins.py` (`total_compiled=58 spills=0 atoms=0`), `verify_a4_sac_full_cudagraphs.py` (`|dh|=0.000e+00`, `max_|dGrad|_vs_eager=0.000e+00`, `saved_bytes=-627,056 B` under stripped Host `sac_full` + `sr63_cuda_graphs` Part B v2.3), and `preflight.py` `10/10 PASS` across `v7_smoke`, `v7_all4`, and `v7_merge`.
  - **Immediate Next Step (`Rule 3`)**: On `v7a` smoke `ok=True` (which benchmarks `1.2B` Part A `C=2048` + Part B `KV=4 hd=128` vs `host_pin_r32_4launch` + Part C `C_kv=512 D=2048` `dual_u4`), immediately submit pre-packed `/workspace/a4_joint_v7a_all4_p200.tar.gz` and post the measured H100 `1.2B` zero-atomic Part B backward numbers on `#dbc99fe`.

## Pre-Packed Submissions Ready on Disk (`Rule 3`, Zero Idle Gap)
1. **Wave-3 Zero-Atomic Standalone Unified Area A4 `v7a` (`#dbc99fe #25` & `#26`)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v7a_smoke.tar.gz` (`sha256=406502b0ed95b40c9640178161999cd7560b0f1f519f93a4700c4f02ba58f032`, `10/10 PASS`).
   - **200-Step All-4-Shapes Tarball**: `/workspace/a4_joint_v7a_all4_p200.tar.gz` (`sha256=e8fca57acbc5099cc7c8bbd5423963cda5a6cda23d684bb7a36526ebcd9a7b1f`, `10/10 PASS`).
2. **Wave-2.1 Fallback (`v6a`)**:
   - **Smoke Tarball**: `/workspace/a4_joint_v6a_smoke.tar.gz` (`sha256=ccf7ac5200528560beffab79ebd289a3b5406f7cac0738fe6571e71bead5dd86`, `10/10 PASS`).
   - **200-Step Tarball**: `/workspace/a4_joint_v6a_all4_p200.tar.gz` (`sha256=cfd1c50c0f1162893979686e8ba46a967c9c81c2b824ab46205601289c25e913`, `10/10 PASS`).

## Completed GPU Jobs & Live Ladder Acceptance
- **LIVE `1.2B` LADDER ACCEPTANCE (`@nanotb-host` `#dbc99fe #25`, commit `02b6424` from frozen `origin/sr-24/a4-joint-v2@ea0ce6adb`)**:
  - Live `1.2B` (`gd_a2 + sac_full` from `step 35,983` / `60%`): **`2,744.7 -> 2,630.7 ms/step`** (**`-114 ms/step`, `1.043x` speedup**), peak reserved **`69.10 -> 64.73 GiB` (`-4.38 GiB`/rank)**, `Step-1 |dL|=5.5e-05`, max cross-pair `|dL|=1.98e-04`.
- **`job 20` (`a4_joint_v3a_all4_p200.tar.gz`) — `ok=True` (`5474.75 s`, `dev_bpb=0.79690`, `dev_access=[]`)**:
  - `130M`: `1.0855x` (`202.63 -> 186.67 ms/step`, `-1.47 GiB`); `300M`: `1.0812x` (`341.18 -> 315.56 ms/step`, `-2.07 GiB`); `520M`: `1.0750x` (`1850.68 -> 1721.54 ms/step`, `-2.88 GiB`); `1.2B`: `1.0434x` (`3666.85 -> 3514.18 ms/step`).
- **`job 19` (`a4_joint_v3a_smoke.tar.gz`) — `ok=True` (`275.34 s`, `130M` `186.13 ms/step`)**.
- **`job 17` (`a4_dyn_sconv_v5f_all4_p200.tar.gz`) — `ok=True` (`3998.99 s`, `dev_bpb=0.81196`)**.
- **`job 16` (`a4_dyn_sconv_v5b_smoke.tar.gz`) — `ok=True` (`405.79 s`)**.
- **`job 13` (`a4_dyn_sconv_v3_all4_p200.tar.gz`) — `ok=True` (`3046.26 s`)**.
- **`job 11` (`a4_dyn_sconv_smoke.tar.gz`) — `ok=True`**.
