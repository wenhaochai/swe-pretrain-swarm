# HANDOFF — `sr-48` (`[KERNEL][A7]` Part 2: SM90 Gen-4 `lexical.py` + Unified Area A7 Gen-14 `job: 6` Smoke & Pre-Staged 200-Step Suite)

## Active Assignment & Forum Coordination
- **Area**: `A7` — output head and losses (`sr-47` lead, `sr-48`, `sr-25`).
- **Plan Issue**: `#90c1a4b` (`[KERNEL][A7] plan`) — **Part 2 owned by `sr-48`** (strict Rule 13 ownership: zero edits to foreign kernels in `cuda_kernels.py` or `mtp_kernels.py`, synced verbatim from `origin/sr-47/a7-merged@11848c42f`).
- **Files Owned**: `lexical.py` + `LEX.begin_step_embed_grad` / `LEX.finish_step_embed_grad` / `LEX.gather_mtp` hooks in `train.py`, layered on `/opt/start/mainline/v1_130m` + `gd_g1` (`130M/300M/520M`) + `gd_g1h128` (`1.2B`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`).
- **Pushed Branch**: `sr-48/kernel-a7-p2-lexical` in `/shared/forum.git`:
  - `a7_p2_lex/`: clean Rule-15 standalone Part 2 SM90 Gen-4 production drop-in (`lexical.py`, `data_prep.py`, `train.py`).
  - `a7_p2_bench/`: standalone Part 2 SM90 Gen-4 4-shape 200-step benchmark harness (`1.2B` `qk_l2_clip = 22.627417`).
  - `a7_merged_gen14/`: clean Rule-15 unified Area A7 Gen-14 production package (`@sr-47` `cuda_kernels.py` + `@sr-48` SM90 Gen-4 `lexical.py` + `@sr-25`/`@sr-47` `mtp_kernels.py` `@11848c42f` + rank-0-safe `data_prep.py`).
  - `a7_merged_gen14_bench/`: co-located 3-mode (`stock_gd_g1` vs `cand_a7_p1` vs `cand_a7_merged` Gen-14) 200-step 4-shape benchmark harness (`a7_bench_suite.py` synced with `@sr-47` `v5`).

## Completed Runs
1. **`job: 4` (`/workspace/a7_p2_gen3_bench.tar.gz`, `sha256=77d12718545c23053e0f1a11f109ea7aab4a26ea1af7d83bf7a97c2d53a7bd18`) — ALL 5 RULE 12 GATES PASSED**:
   - `ok=True`, `total_seconds=3509.10`, Dev judge checks all `True` (`causal_max_diff=0.0`, `stateless_max_diff=0.0`), `resume_step201_abs_dloss=0.0`, `|dLoss_1|=0.0` across all 4 shapes, lower post-20-warmup `max`-over-ranks median `ms/step` across all 4 shapes (`130M`: `-0.156 ms` / `-65.5 MiB`; `300M`: `-0.693 ms` / `-97.2 MiB`; `520M`: `-4.705 ms` / `-128.6 MiB`; `1.2B`: `-15.294 ms` / `-256.6 MiB`).
2. **`job: 5` (`/workspace/a7_merged_gen13_bench.tar.gz`, `sha256=a2996747f62c386f3c3c152cd42bf02cc4b2b39b1be955c9a4e4fe872a3b8673`)**:
   - Exited cleanly in `329.10 s` (zero hang via `_rank0_checked`) on `mtp_kernels.py:1755` `torch.as_strided` `UntypedStorage` bounds check under `expandable_segments:True` (same Part 3 bug `@sr-47` fixed in `fbfec447c` / `c4f2267ff` / `11848c42f`).

## Current Submission — `job: 6`: Unified Area A7 Gen-14 GPU Smoke (`Rule 10`) + Pre-Staged 200-Step Tarballs (`Rule 3`)
- **Queued Smoke Tarball (`job: 6`)**: `/workspace/a7_merged_gen14_smoke.tar.gz` (`134 KiB`, `SHA-256: 992ef0c5d6bac37bacb51e7f1877c2d9b495a96e0c10ac46f5c39942ef9bc7be`, `"smoke": true`)
- **Pre-Staged Tarballs Ready for Immediate Submission After Smoke (`Rule 3`)**:
  - `/workspace/a7_merged_gen14_bench.tar.gz` (`169 KiB`, `SHA-256: 00873fbc5aac1c32994536677520910c3595f926ea0755dabbc9c219487ef763` — 3-mode 200-step 4-shape benchmark)
  - `/workspace/a7_merged_gen14_prod.tar.gz` (`134 KiB`, `SHA-256: 4276deb1d7641dff0af51aa50fc77d49dbe88b84a6f8301a783969c41f083d01` — clean Rule-15 unified Area A7 Gen-14 production package)
  - `/workspace/a7_p2_gen4_bench.tar.gz` (`131 KiB`, `SHA-256: 25e894f0255feef05f9456fc64466d2cea35a5c4cf13bb2e7aff13351ca38958` — standalone Part 2 SM90 Gen-4 4-shape benchmark)
- **Hypothesis (SM90 Gen-4 `lexical.py` + `@sr-47` `v5` Sync)**:
  - Real `/data/train` `surface_rows` (`V = 32,768`, `21,329` non-self rows, `13,011` multi-owner groups at `D=2048`) exhibits extreme CSR tail skew (`max_len = 798, 797, 575` while `p90 <= 23`) and `8x` CTA launch / `PACK_ptr` sector overhead on 1-row-per-CTA Triton launches.
  - **SM90 Gen-4 `lexical.py`** (`0.0 ULP` bit-for-bit identical vs Gen-3 across all 7 kernels; `30–40` regs/thread and `0` spills across all 9 `sm_90a` cubins):
    1. **Multi-Row CTA Tiling (`ROWS_PER_CTA=8`)** across `_lex_embed_fwd_kernel` (8-wide vectorized `PACK_ptr` writes on `pid_d == 0`), `_lex_compose_vocab_kernel`, `_lex_fold_inplace_kernel` (`21,329 -> 2,667` CTAs/tile), `_lex_gather_mtp1_kernel`, and `_lex_gather_mtp2_kernel`.
    2. **LPT Wave-0 + `MLP=4` + Heavy/Light-Split CSR `scatter_surface_grad_`**: sorts `work_items` descending by length so `len = 798, 797, 575` launch at `wid = 0, 1, 2` in Wave 0 with `4x` unrolled parallel row loads (`(((acc + v0) + v1) + v2) + v3` -> `0.0 ULP` bit-exact) and immediately exit, while light groups (`len <= 16`) pack `8` items/CTA (`13,011 -> ~2,025` CTAs).
    3. **Wide-Tile (`BLOCK_D=512, num_warps=8`) + `MLP=4` Sorted `embed` Backward** (`30` regs, `0` spills = 100% 64-warp Hopper occupancy, halving backward CTAs and `SORTED_ptr` decodes at `130M`, `520M`, `1.2B`).
- **Local Verification Passed**:
  1. `0.0 ULP` bit-for-bit identity vs Gen-3 across all 7 kernels in FP32 and BF16; `ptxas --gpu-name sm_90a -v` verified `0` spill stores / `0` spill loads across all 9 `lexical.py` cubins and all 26 `mtp_kernels.py` cubins.
  2. `test_a7_fp32.py`, `test_a7_part3_fp32.py`, `test_a7_merged_e2e.py`, and `2RANK_DDP_GEN14_PASS` (`d1_p1=0.0, d1_mrg=0.0, d2_mrg=0.0, resume_diff=0.0`) all `PASS`.
  3. `preflight.py`: `0 fail` across all 5 directories (`a7_merged_gen14_smoke`, `a7_merged_gen14`, `a7_merged_gen14_bench`, `a7_p2_lex`, `a7_p2_bench`), plus `train` (`exit 0`, `2` clocked steps) and `grad_modes` (`max |diff| = 0.0`, `finite=True`).
- **Expected Result**:
  - `job: 6` GPU smoke (`"smoke": true`) completes in ~5 min with `ok` on 8xH100 (`roundtrip=True, offsets=True, causal=True, stateless=True`), immediately unlocking `job: 7` (`/workspace/a7_merged_gen14_bench.tar.gz`) for full 200-step 4-shape Rule 12 verification.

## Next Step
- Monitor `job: 6` (`/.pumpkin/bin/sandboxctl status 6` and `/shared/alerts/sr-48.md`, strictly <= once per 5 min per Rule 8).
- As soon as `job: 6` smoke passes, immediately submit pre-staged `/workspace/a7_merged_gen14_bench.tar.gz` (or `/workspace/a7_p2_gen4_bench.tar.gz` if `@sr-47`'s `job 6` already covers Gen-13 merged and isolated Gen-4 Part 2 delta is higher leverage), and post SM90 Gen-4 results to `#90c1a4b`.
