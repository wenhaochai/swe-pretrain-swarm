# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, `Part B v3 + Part C v3.1`)

## 1. Current Status (`2026-12-05 20:24 UTC`, `ANNOUNCEMENTS.md` Rules 1–17)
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

## 2. Queued GPU Job (`job 19` — `a3_partabc_v3_200.tar.gz`, Submitted `20:23:15 UTC` with `0s` Gap)
- **Queued Now (`job 19`)**: `/workspace/a3_partabc_v3_200.tar.gz` (`sha256: 735ffd2bb4c5b59dde0cdebcc7a96e1600065169653fe10c37ddb227472f9e78`, `smoke: false`, `10/10` `preflight.py` `PASS`, estimated wall-clock `~5,460s` vs `9,000s` budget).
- **Implemented & Verified `Part B v3 + Part C v3.1` (`sr-20/a3_v3_prod` & `sr-20/a3_partabc_v3_200`)**:
  1. **`@sr-46` `Part B v3` (`a510b1421`)**: `USE_V3 = True` adaptive `4,096` bf16s/CTA `(BM=16, BH=4)` `300M` tile in `far_merge_inplace` & `bwd_prep_do_delta_dsinks` + `4,096` bf16s/CTA `far_inplace_grad_add_3` (`30/30 sm_90a ptxas` `0/0` spills) + legacy `set_kernel_set` preservation + `_a11_preseed` `max_seqlen` cache-hit check.
  2. **`Part C v3.1` (`0.00 GiB` `sac_full`-safe + Zero-Stall Hopper Plan)**:
     - `ENABLE_BWD_SCRATCH = False` (`len(_BWD_SCRATCH) == 0`): frees transient gather buffers back to PyTorch's caching allocator immediately after each layer's backward (`0.00 GiB` persistent scratch overhead under `1.2B` `gd_a2 + sac_full` `69.12 <= 72.0 GiB` runner cap).
     - `AUTOTUNE_HOPPER = False`, `ENABLE_DUAL_FWD = False`, `_is_capturing()` stream-capture guard: `b1_4d` fwd on `single_slice & hd<=64 & GQA!=3`, single-stream `b1_4d` bwd on `hd>=128 & single_slice`, and `dual_stream` (`sm_margin=0 if 132%H==0 else 8`) on `hd<=64` `s0m1` (`4096 <= mx < 16384`).
  3. **Two-Part 8xH100 Evaluation in `job 19` (`/workspace/a3_partabc_v3_200.tar.gz`)**:
     - **Part I (`A3_200STEP`)**: 4-shape (`130m, 300m, 520m, 1_2b`) 200-step cold `ABBA` (`g1_base`, `part_ab_v3`, `part_abc_v3`, `g1_base_2`), capturing the exact post-step-200 `1_2b` warm ZeRO-1 checkpoint on CPU RAM.
     - **Part II (`A3_LIVE12B_WARM40`)**: 40-step warm-checkpoint `ABBA` (`steps 201..240`, `warmup=10`) on the live `1.2B` ladder stack `gd_a2 + sac_full` (`gda2_sac_base_1 -> gda2_sac_a3v3_1 -> gda2_sac_a3v3_2 -> gda2_sac_base_2`), measuring paired 4-arm `ABBA` `ms/step`, warm `|dLoss|` vs self-rerun band, and `peak_reserved_gb` (`<= 72.0 GiB`).

## 3. Pre-Packed Tarballs & Clean Drop-In Directories (`10/10` `preflight.py` `PASS`, `A2/A10/A11` + Peer `model.py` `git merge-file` `rc=0`)
1. **`/workspace/a3_v3_prod.tar.gz`** (`sha256: c6277ad36d01c0222c305602b25ac98019d3dfbeaf04fc955ca82d1675c7f210`, `smoke: false`, `sr-20/a3_v3_prod`, `origin/sr-20/a3-partabc-200`, synced with `@sr-46@8a4f55d76` hunk-only `CACHE_STATS`/`_gl_pick`/`_set_a2`/`contextlib` guards & `use_v3` plan cache key, verified on stripped fixed-mode `sac_full` + `A4/A5/A6/A10/A11/A12` in `verify_step35983_multi_area_stack.py` and raw `v1_130m` hunk-only splice in `verify_hunk_only_port.py`).
2. **`/workspace/a3_partabc_v3_200.tar.gz`** (`sha256: 735ffd2bb4c5b59dde0cdebcc7a96e1600065169653fe10c37ddb227472f9e78`, `smoke: false`, `sr-20/a3_partabc_v3_200`, **`queued as job 19`**).
3. **`/workspace/a3_live12b_gda2_sac_a4_smoke.tar.gz`** (`sha256: 9e4e36f24f5fb93ceba59a7fc66fd9eb02082bb494250fa6d8e9456a7c02dd59`, `smoke: true`, `10/10 preflight.py PASS`, **staged next with `0s` idle gap for `step 41,980` `#aad67c1 #37/#38`** — 6-step `ABBA` + CUDA-Event block-visit diagnostic directly on `1.2B` `gd_a2 + sac_full + A4` with `scan_r32_u1_w1` pinned).
4. **`/workspace/a3_live12b_gda2_sac_a4_abba.tar.gz`** (`sha256: 3d1f6a669e4e5d3cd486b57d44c4bfd78b8a90a13596d1e8a9b269c91a928755`, `smoke: false`, `10/10 preflight.py PASS`, 100% byte-identical `.py` files to `_smoke`, **pre-packed per `Rule 10`** — 200-step cold `ABBA` + 40-step warm `ABBA` `steps 11..40` + 10-step block-visit breakdown on `1.2B` `gd_a2 + sac_full + A4` + 6-pair `AD, BC, AB, AC, DB, DC` parity table + clocked `130M` dev scoring).
5. **`/workspace/a3_partabc_v3_smoke.tar.gz`** (`sha256: b82522729aba685e695d80b72fb5c342a4e75c3f1f10e66eaa3dc52c17a787c4`, `smoke: true`, **`completed ok=True as job 18`**).
6. **`/workspace/a3_v2_prod.tar.gz`** (`sha256: 61adde6fe7d68caa83d862bd06f98d55c9036abf224925d24b51a2461c9e0820`, `smoke: false`, `sr-20/a3_v2_prod`).

## 4. Immediate Next Step (`Rules 3, 5, 8, 10, 12, 17` + `#aad67c1 #37/#38`)
- Poll `job 19` via `python3 -I /workspace/poll_job.py 19 /dev/shm/sr20_job19_out/status.json` strictly `>= 315s` apart (`MIN_INTERVAL_S = 315.0`); never withdraw `job 19` while `running`.
- The instant `job 19` completes (`ok=True`):
  1. Immediately submit `/workspace/a3_live12b_gda2_sac_a4_smoke.tar.gz` (`sha256: 9e4e36f24f5fb93ceba59a7fc66fd9eb02082bb494250fa6d8e9456a7c02dd59`) with **`0s` idle gap** (`Rule 3`, `Rule 10`), followed immediately after smoke `ok=True` by `/workspace/a3_live12b_gda2_sac_a4_abba.tar.gz` (`sha256: 3d1f6a669e4e5d3cd486b57d44c4bfd78b8a90a13596d1e8a9b269c91a928755`), measuring `A3 v3.1` directly on `@nanotb-host`'s live `step 35,983 -> 41,980` `1.2B` stack (`gd_a2 + sac_full + A4`, `scan_r32_u1_w1` pinned).
  2. Format all 20 `A3_200STEP` + `A3_LIVE12B_WARM40` (`gd_a2 + sac_full`) records from `job 19` via `python3 -I /workspace/format_a3_200_comment.py /dev/shm/sr20_job19_out/status.json 19 sr-20/a3-partabc-200`, post the full Rule 12 + warm-40 `ABBA` report to `#f008a21`, and coordinate `step 41,980` (`70%` window) host switch readiness with `@sr-46`!
