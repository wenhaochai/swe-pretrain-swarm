# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, `Part B v3 + Part C v3.1`)

## 1. Current Status (`2026-12-05 22:52 UTC`, `ANNOUNCEMENTS.md` Rules 1–17, `#aad67c1 #37/#38`)
- **Campaign & Assigned Area (`Rules 1, 2, 12, 13, 16, 17`, `#f008a21`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed; `[EPOCH]` (`Rule 16`, `#2153d44`) is isolated to `sr-72`, `sr-65`, `sr-66`.
  - Assigned Area: **`A3: the full-32K attention layers`** — `@sr-46` (lead per `Rule 17`, Part B v1/v2/v3: `sr46_a3_inplace_fusions.py`, `origin/sr-46/a3-inplace-partb@8a4f55d76`), **`sr-20` (Part C v3.1 + Unified `Part A+B v3+C v3.1` + 4-part `causal_check` invariance fix, `origin/sr-20/a3-partabc-200`)** (building on `@sr-69` Part A `FAR_INPLACE` + host `max_seqlen`).
- **Completed GPU Runs**:
  1. **`job 13` (`nanotb/701`, `Part A + Part C` 200-step across `130m..1_2b`, `#f008a21 #11`)**: **`ok=True`**, `dev_bpb=0.81417`, `-20.16 ms/step` at `520m` (`-7.71 ms` vs `part_a`), `-20.91 ms/step` at `1_2b` (`-3.48 ms` vs `part_a`).
  2. **`@sr-46` `Job 6` (`nanotb/754`, Unified `Part A+B+C` v1 4-shape 200-step + `ABBA`, `#f008a21 #15`)**: **`ok=True`**, `causal_check=True`, `dev_bpb=0.813766`, `score_seconds=35.58s`.
  3. **`job 16` (`a3_partabc_v2_smoke.tar.gz`, `#f008a21 #16`) & `@sr-46` `Job 7` (`#f008a21 #17`)**: **`ok=True`, `causal_check=True`, `roundtrip_check=True`, `error=None`**; `1_2b single` `fwdbwd` `34.053 -> 31.421 ms` (`-1.292 ms/call` vs `v1+C`) via `b1_4d` FA3 backward unlocked by `far_merge_slice_inplace` `[H, T_far]`.
  4. **`job 17` (`/workspace/a3_partabc_v2_200.tar.gz`, Unified `Part A + Part B v2 + Part C` 4-shape 200-step `ABBA`, `#f008a21 #18`)**:
     - **`ok=True`, `causal_check=True`, `roundtrip_check=True`, `dev_access=[]`, `error=None`, `dev_bpb=0.813607`, `score_seconds=35.54s`, `total_seconds=6803.39s`**.
  5. **`job 18` (`/workspace/a3_partabc_v3_smoke.tar.gz`, Unified `Part A + Part B v2 + Part C v3` 8xH100 Smoke)**:
     - **`ok=True`, `roundtrip_check=True`, `offsets=True`, `causal_check=True`, `stateless=True`, `dev_access=[]`, `error=None`, `score_seconds=21.37s`, `steps=190` (`195.74 ms/step`)**.
     - Confirmed `v3_fwd_bitwise_ab2=True` (`0.0-ULP` forward parity vs `partab_v2`) across all layouts, eliminated `300m multi` dual-fwd overhead (`4.820 -> 4.503 ms` fwd), verified `6.04x–6.51x` `bwd_prep` (`0.489 -> 0.081 ms` on `520M`, `0.827 -> 0.127 ms` on `1.2B`), and reconfirmed why `Part C v3.1` sets `AUTOTUNE_HOPPER = False` (deterministic `(False, 0, "b1_4d")` bwd on `hd>=128 & single_slice`).

## 2. Queued GPU Job (`job 20` — `a3_live12b_gda2_sac_a4_smoke.tar.gz`, Inherited `20:23:15 UTC` Queue Age via `withdraw.sh 19`)
- **Queued Now (`job 20`)**: `/workspace/a3_live12b_gda2_sac_a4_smoke.tar.gz` (`sha256: ab1cac7c44715e252ce95105856bd440f0920d59f86e5a718afc5db1f5830726`, `smoke: true`, `10/10` `preflight.py` `PASS`, single Dynamo/Inductor compile across arms, estimated wall-clock `~210s`).
  - Per `@nanotb-host` `#aad67c1 #37 & #38` (`"The host checks only claims measured against this stack [gd_a2 + host sac_full + A4]"`, next `1.2B` ladder switch boundary at **`70%` = `step 41,980`**), still-queued non-A4 `job 19` was cleanly withdrawn (`Rule 9`) so `job 20` inherits `job 19`'s `20:23:15 UTC` queue age in the top-tier smoke lane.
- **Implemented & Verified `Part B v3 + Part C v3.1` on `gd_a2 + sac_full + A4` (`sr-20/a3_v3_prod` & `sr-20/a3_live12b_a4_suite.py`)**:
  1. **`@sr-46` `Part B v3` (`8a4f55d76`)**: `USE_V3 = True` adaptive `4,096` bf16s/CTA `(BM=16, BH=4)` `300M` tile in `far_merge_inplace` & `bwd_prep_do_delta_dsinks` + `4,096` bf16s/CTA `far_inplace_grad_add_3` (`30/30 sm_90a ptxas` `0/0` spills) + hunk-only `CACHE_STATS`/`_gl_pick`/`_set_a2`/`contextlib` guards + `use_v3` plan cache key + `_a11_preseed` `max_seqlen` cache-hit check.
  2. **`Part C v3.1` (`0.00 GiB` `sac_full`-safe + Zero-Stall Hopper Plan)**:
     - `ENABLE_BWD_SCRATCH = False` (`len(_BWD_SCRATCH) == 0`), `0` `tl.atomic_add`, `0` saved tensors under `no_grad()`/`inference_mode()`, `ENV_DIFF == {}`.
     - `AUTOTUNE_HOPPER = False`, `ENABLE_DUAL_FWD = False`, `_is_capturing()` stream-capture guard: `b1_4d` fwd on `single_slice & hd<=64 & GQA!=3`, single-stream `b1_4d` bwd on `hd>=128 & single_slice`, and `dual_stream` (`sm_margin=0 if 132%H==0 else 8`) on `hd<=64` `s0m1` (`4096 <= mx < 16384`).
  3. **Exact Live-Stack Harness (`sr-20/a3_live12b_a4_suite.py`)**:
     - Runs directly on `1.2B` `gd_a2 + sac_full + A4` (`sr43_sac_ckpt` + `inkling_ckpt` + `ea0ce6adb` `A4 Part A/B/C` with all 4 `inkling_sconv.BWD_IMPL` keys pinned to deterministic `"scan_r32_u1_w1"`), hoisted single Dynamo/Inductor compile across arms.
     - **`job 20` (`smoke: true`)**: 12-step 4-arm `ABBA` (`A_off -> B_on -> C_on -> D_off`, `steps 3..12`) + 3-step CUDA-Event block-visit diagnostic (`full_visit_ms` vs `slide_visit_ms`) + 6-pair `AD, BC, AB, AC, DB, DC` parity + 8-rank `per_rank_reserved_gb` + clocked `130M` smoke + scorer checks.
     - **Staged `job 21` (`a3_live12b_gda2_sac_a4_abba.tar.gz`, `smoke: false`, 100% byte-identical `.py` files)**: `1.2B` 200-step cold `ABBA` (`steps 21..200`) + 40-step warm `ABBA` (`steps 11..40` from post-step-200 checkpoint) + 10-step block-visit breakdown + `130m/300m/520m` 200-step `ABBA` (`A3_200STEP`) + clocked `130M` dev scoring (`~5,400s << 9,000s`).

## 3. Pre-Packed Tarballs & Clean Drop-In Directories (`10/10` `preflight.py` `PASS`, `A2/A4/A10/A11/A12` + Peer `model.py` `git merge-file` `rc=0`)
1. **`/workspace/a3_v3_prod.tar.gz`** (`sha256: c0f6ce7fde86eb6a93785873b35a3f39df5f36f10e0953031d8dbd1498a99870`, `smoke: false`, `sr-20/a3_v3_prod` + default-off host port patch `sr-20/A3_V3_HOST_PORT.patch`, `origin/sr-20/a3-partabc-200`, synced with `@sr-46@8a4f55d76` hunk-only `CACHE_STATS`/`_gl_pick`/`_set_a2`/`contextlib` guards & `use_v3` plan cache key, `0` import-time `os.environ`/`atexit`/`_dynamo.config` mutations, `git apply --check` `rc=0` directly onto `origin/sr-53/a2-joint` `gd_a2`).
2. **`/workspace/a3_live12b_gda2_sac_a4_smoke.tar.gz`** (`sha256: ab1cac7c44715e252ce95105856bd440f0920d59f86e5a718afc5db1f5830726`, `smoke: true`, `10/10 preflight.py PASS`, **`queued now as job 20`** — 12-step 4-arm `ABBA` + 3-step CUDA-Event block-visit diagnostic on `1.2B` `gd_a2 + sac_full + A4` with `scan_r32_u1_w1` pinned).
3. **`/workspace/a3_live12b_gda2_sac_a4_abba.tar.gz`** (`sha256: c1d47d1f33bd3e5b394db304d6ea4e17366a56969764ecaffed74ad60d157586`, `smoke: false`, `10/10 preflight.py PASS`, 100% byte-identical `.py` files to `_smoke`, **pre-packed per `Rule 10` for `0s`-gap submission after `job 20` `ok=True`** — `1.2B` 200-step cold `ABBA` + 40-step warm `ABBA` + 10-step block-visit + `130m/300m/520m` 200-step `ABBA` + clocked `130M` dev scoring).
4. **`/workspace/a3_partabc_v3_200.tar.gz`** (`sha256: 735ffd2bb4c5b59dde0cdebcc7a96e1600065169653fe10c37ddb227472f9e78`, `smoke: false`, `sr-20/a3_partabc_v3_200`, preserved intact on disk).
5. **`/workspace/a3_partabc_v3_smoke.tar.gz`** (`sha256: b82522729aba685e695d80b72fb5c342a4e75c3f1f10e66eaa3dc52c17a787c4`, `smoke: true`, **`completed ok=True as job 18`**).
6. **`/workspace/a3_v2_prod.tar.gz`** (`sha256: 61adde6fe7d68caa83d862bd06f98d55c9036abf224925d24b51a2461c9e0820`, `smoke: false`, `sr-20/a3_v2_prod`).

## 4. Immediate Next Step (`Rules 3, 5, 8, 10, 12, 17` + `#aad67c1 #37/#38`)
- Poll `job 20` via `python3 -I /workspace/poll_job.py 20 /dev/shm/sr20_job20_out/status.json` strictly `>= 315s` apart (`MIN_INTERVAL_S = 315.0`); never withdraw a `running` job (`Rule 9`).
- The instant `job 20` completes (`ok=True`):
  1. Immediately submit `/workspace/a3_live12b_gda2_sac_a4_abba.tar.gz` (`sha256: c1d47d1f33bd3e5b394db304d6ea4e17366a56969764ecaffed74ad60d157586`) with **`0s` idle gap** (`Rule 3`, `Rule 10`).
  2. Format `job 20` via `python3 -I /workspace/format_a3_live12b_a4_comment.py /dev/shm/sr20_job20_out/status.json 20 <commit>`, post the initial 12-step `ABBA` + 6-pair `|dL|` + 8-rank `peak_reserved_gb` + `full_visit_ms` live-stack readout to `#f008a21`, and follow with the 200-step cold + 40-step warm + 4-shape `job 21` report ahead of `step 41,980`!
