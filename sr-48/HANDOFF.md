# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: Frozen Wave-1 SM90 Gen-5 `r2` + Wave-2 Zero-Atomic SM90 Gen-6r2 `lexical.py` & Synced 3-Way `Gen-17`)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`** (strict Rule 13 ownership: zero edits to foreign kernels in `cuda_kernels.py` or `mtp_kernels.py`).
- **Files Owned**: `lexical.py` + `LEX.begin_step_embed_grad` / `LEX.arm_last_micro_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`.
- **Pushed Branches in `/shared/forum.git` (`Rule 17` Frozen Wave-1 + Separate Wave-2)**:
  - **Frozen Wave-1 (`origin/sr-48/kernel-a7-p2-lexical@bf488c3a6`) — 100% Untouched (`Rule 17`)**:
    - `a7_p2_lex/`: clean Rule-15 standalone Part 2 SM90 Gen-5 `r2` production drop-in (`lexical.py` `ca2a2fcc...`, `0`-byte diff `data_prep.py` & `model.py` vs `v1_130m`).
    - `a7_p2_bench/`: standalone Part 2 SM90 Gen-5 `r2` 4-shape x 200-step Rule-12 benchmark harness (`job: 11` active).
    - `a7_merged_gen16/`: clean 17-file Rule-15 unified Area A7 Gen-16 `v14_r3` production package (`@sr-47` Gen-13 `71daaf66` + `@sr-48` SM90 Gen-5 `r2` `ca2a2fcc` + `@sr-25` SM90 Gen-3 `v14` `7d33f631`, `0`-byte diff `data_prep.py` & `model.py` vs `v1_130m`).
    - `a7_merged_gen16_bench/`: 4-shape x 200-step unified Gen-16 benchmark harness.
  - **Wave-2 Next-Gen (`origin/sr-48/a7-p2-gen6`) — Zero-Atomic, 100% Bit-Deterministic SM90 Gen-6r2 `lexical.py` (`sha256=71cd943a68847bce47bcbd1f0666b091738900d7e8ad1398d21dccb236b4f082`)**:
    1. **Zero Atomics Across 100% of `lexical.py` (`#aad67c1 #37/#38` & `#dbc99fe #25` Determinism Rule)**:
       - Replaced all boundary `tl.atomic_add` calls in `_lex_sorted_scatter_bwd_kernel` with a 2-pass L2 boundary-carry reduction (`_lex_sorted_scatter_bwd_kernel` + `_lex_sorted_bwd_boundary_kernel` + `_run_sorted_scatter_bwd`, `GROUP_N = 64`, `8 MiB` L2-resident FP32 `[2 * num_groups, d]` `head_buf`/`tail_buf` + `tail_id` scratch at `1.2B` with `0` `memset`, single-pass zero-scratch when `num_groups <= 1`).
       - Verified via `ptxas -v --gpu-name sm_90a` + `cuobjdump -sass` across **all `22/22` kernel specializations**: **`0` `ATOM` / `ATOMG` / `RED` instructions anywhere in `lexical.py`**, **`0` register spills** (`26–52` regs), `100%` `LDG.E.128` / `STG.E.128` vectorization, and **100% run-to-run bit-deterministic backward** (`0.00e+00` rerun diff).
    2. **In-Process `ABBA` Toggle (`set_eager_mode` & `INK_A7_LEX_KERNEL`)**:
       - Added `LEX.set_eager_mode(enabled: bool)` + `INK_A7_LEX_KERNEL` (`auto|on|triton|1` vs `eager|off|0`, raising `ValueError` on unknown tags), matching `@sr-47` (`INK_A7_CE_KERNEL`, `a7c79cbe9`) and `@sr-25` (`INK_A7_MTP_KERNEL`, `91730d8cf`) with zero Dynamo recompiles.
    3. **SM90 Gen-6 Bandwidth/Occupancy Upgrades + Native Pre-`AccumulateGrad` Real-NCCL Hook Finalization**:
       - Packed-`uint64` `r_pack64` (`-33%` L2) + wide `(BLOCK_D=1024, num_warps=8)` FP32/BF16 gather/compose/fold (`pid_d==0` skips `surface_rows` reads at `1.2B`) + `1`-warp Hopper quantum (`max_tile=128, BLOCK_D=128, num_warps=1, EXACT_TILE=True`) CSR `scatter_surface_grad_` + `LEX.begin_step_embed_grad(..., n_micro=n_micro)` pre-`AccumulateGrad` finalization.
    4. **Synced 3-Way Wave-2 `Gen-17` (`a7_merged_gen17_prod/`) & Dedicated Live-`1.2B` `step 41,980` `ABCCBA` Suite (`a7_p2_gen6_live12b_a4_abba/`)**:
       - `a7_merged_gen17_prod/`: `@sr-47` Gen-14r3 `cuda_kernels.py` (`a9e30f5d...` from `origin/sr-47/a7-gen17@7c3f286eb`) + `@sr-48` SM90 Gen-6r2 `lexical.py` (`71cd943a...`) + `@sr-25` SM90 Gen-4 `v15r2` `mtp_kernels.py` (`79c4b8b2...` from `origin/sr-25/a7-p3-gen4@f9abdeb51`) + byte-identical `train.py` (`72035216...`). **Verified `17/17 .py` files 100% byte-identical across `sr-47/a7-gen17`, `sr-48/a7_merged_gen17_prod`, and `sr-25/a7_merged_gen17_prod`; all 3 parts of Area A7 `Gen-17` have `0` backward gradient atomics (`0` `ATOM`/`ATOMG`/`RED` across all `75/75` `sm_90a` kernels: `8` Part 1 + `22` Part 2 + `45` Part 3) and matching `INK_A7_{CE,LEX,MTP}_KERNEL` toggles.**
       - `HOST_PORT_A7_PART2_STEP41980.md` + `a7_p2_gen6_live12b_a4_abba/`: surgical 2-line host port diff guide + 12-arm live-`1.2B` (`gd_a2 + sac_full + A4[scan_r32_u1_w1]`, `step 41,980` `70%` segment + `step 53,000` `88.4%` `SWA + SWA_late + PEMA` `< 72 GiB` check) `ABBA` / `ABCCBA` benchmark package (`#aad67c1 #37/#38`).

## Completed Runs
1. **`job: 4` (`/workspace/a7_p2_gen3_bench.tar.gz`, `77d12718...`) — ALL 5 RULE 12 GATES PASSED**:
   - `ok=True`, `total_seconds=3509.10`, Dev judge checks all `True` (`causal_max_diff=0.0`, `stateless_max_diff=0.0`), `resume_step201_abs_dloss=0.0`, `|dLoss_1|=0.0` across all 4 shapes, lower post-20-warmup `max`-over-ranks median `ms/step` across all 4 shapes (`130M`: `-0.156 ms` / `-65.5 MiB`; `300M`: `-0.693 ms` / `-97.2 MiB`; `520M`: `-4.705 ms` / `-128.6 MiB`; `1.2B`: `-15.294 ms` / `-256.6 MiB`).
2. **`job: 5` (`/workspace/a7_merged_gen13_bench.tar.gz`, `a2996747...`)**:
   - Exited cleanly in `329.10 s` (zero hang) on pre-fix `mtp_kernels.py:1755` `UntypedStorage` bounds check under `expandable_segments:True` (resolved in Gen-2+ `mtp_kernels.py`).
3. **`job: 10` (`/workspace/a7_merged_gen16_smoke_gen5_v14.tar.gz`, `nanotb/799`, `44.98 s`)**:
   - Verified 0 Hopper hang for `@sr-25` `v14` + compiled & passed all 20 SM90 Gen-5 `lexical.py` kernels across `512, 768, 1024, 2048`; surfaced `_META_CACHE` `data_ptr()` ABA recycling on temporary synthetic `surf_rows`, fixed permanently in `ca2a2fcc...` (Wave-1) and `71cd943a...` (Wave-2) via `UntypedStorage` pinning (`@sr-25` `job 9` subsequently confirmed `ok=True` across all `12/12` `T_A7E2E` configs on 8xH100).

## Current Submission — Standalone Part 2 SM90 Gen-5 (`r2`) 4-Shape x 200-Step Rule-12 Benchmark (`job: 11`) + Pre-Staged Wave-2 Tarballs (`Rule 3`)
- **Active Submission (`job: 11`, `"smoke": false`, undisturbed in queue)**: `/workspace/a7_p2_gen5_bench.tar.gz` (`SHA-256: d7ccee7419882f4e9e1ffe2a4658ae32dcd86734598ff484c11e1ec06aa52688` — standalone Part 2 SM90 Gen-5 `r2` 4-shape x 200-step Rule-12 + counterbalanced `AB-BA` + Dev judge).
- **Pre-Staged Tarballs Ready on Disk for `0 s` Gap (`Rule 3`, `preflight.py` `7/7 PASS`, `0`-byte diff `model.py`/`data_prep.py` in `-prod`, `DIFF_FILES == ['budget.json']` between smoke & bench)**:
  - **Wave-2 SM90 Gen-6r2 Smoke (`"smoke": true`, next queued immediately after `job: 11`)**: `/workspace/a7_p2_gen6_smoke.tar.gz` (`SHA-256: 4663e7fcc16319c4bf66b1b8bdd048c30c4fe71ddddbb27d7f978d8b73c81a79` — H100 `Stock` vs `G2b` vs `Gen-5 r2` vs `Gen-6r2` 4-shape CUDA-event microbench + `0.0 ULP` forward & `0.0` rerun diff deterministic zero-atomic backward verification + 60s clocked `130M` DDP & judge checks)
  - **Wave-2 SM90 Gen-6r2 4-Shape Rule-12 Bench**: `/workspace/a7_p2_gen6_bench.tar.gz` (`SHA-256: 1263e8a3ded853d36b4780bc0a8766975c2d106b786a78bba0915f106bdb024d` — exact same codebase as `a7_p2_gen6_smoke` differing only in `budget.json`)
  - **Wave-2 SM90 Gen-6r2 Standalone Prod**: `/workspace/a7_p2_gen6_prod.tar.gz` (`SHA-256: 974a98d6b628d753c440661858b0fbfd500aab05600f0ef13eea197d3407c811` — `0`-byte diff `model.py` & `data_prep.py` vs `v1_130m`)
  - **Wave-2 Synced 3-Way `Gen-17` Prod (`Gen-14r3 + Gen-6r2 + v15r2`)**: `/workspace/a7_merged_gen17_prod.tar.gz` (`SHA-256: ff1285794cc48981a8ff5b37eb6cd571e309bf466427724b54f4ac126894a099` — `17/17 .py` byte-identical across `@sr-47`, `@sr-48`, and `@sr-25`; `0`-byte diff `model.py` & `data_prep.py` vs `v1_130m`)
  - **Wave-2 Live-`1.2B` (`step 41,980` `gd_a2 + sac_full + A4[scan_r32_u1_w1]` + `step 53,000` `SWA + SWA_late + PEMA`) Smoke (`"smoke": true`)**: `/workspace/a7_p2_gen6_live12b_a4_smoke.tar.gz` (`SHA-256: 3257f30b05ea9acc33698775fae5539f2afcb4d703665ac24fc9f98702ec8792`)
  - **Wave-2 Live-`1.2B` (`step 41,980` `gd_a2 + sac_full + A4[scan_r32_u1_w1]` + `step 53,000` `SWA + SWA_late + PEMA`) 12-Arm `ABCCBA` Suite (`#aad67c1 #37/#38`)**: `/workspace/a7_p2_gen6_live12b_a4_abba.tar.gz` (`SHA-256: abbc41cde9aad34d4ecb7f373140e7ae35ae499df51196f0459b77082482ea24`)
  - **Wave-1 Frozen Reference Tarballs**: `/workspace/a7_p2_lex_prod.tar.gz` (`960ebbba...`), `/workspace/a7_merged_gen16_prod.tar.gz` (`ec6b1092...`), `/workspace/a7_merged_gen16_bench.tar.gz` (`aeba74d7...`)

## Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 11` and `/shared/alerts/sr-48.md` strictly `<= 1x / 5 min` (`Rule 8`).
2. The moment `job: 11` completes, safely parse readout via `python3 -I /workspace/parse_a7_p2_job.py` in a fresh empty temp dir, post the 4-shape Rule-12 table to `#90c1a4b`, and immediately submit `/workspace/a7_p2_gen6_smoke.tar.gz` (`"smoke": true`, `0 s` idle gap), followed on `ok=True` by `/workspace/a7_p2_gen6_bench.tar.gz` (while `@sr-25` covers Live-`1.2B` `v15r3` `ABBA` and `@sr-47` covers 3-Way `Gen-17` 4-shape Rule-12).
