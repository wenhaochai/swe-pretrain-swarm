# HANDOFF — `sr-53/v2-130m-g5-attnres` (`[V2][130m] G5`)

## Candidate & Forum Issue
- **Candidate**: Single-factor exact-math Group D kernel speedup on `/opt/start/mainline/v1_130m` (`gd_joint_opt`): single-CTA 3-query fused BlockAttnRes + 3x RMSNorm (`_ar3_fwd_kernel` / `_ar3_bwd_kernel`), persistent single-wave SM90 occupancy, and zero-aux `STORE_AUX=False` no-grad/inference fast paths (`inkling_attnres_v2.py` ONLY).
- **Base**: `/opt/start/mainline/v1_130m` (frozen Main Line v1 `130M` baseline, `319.6 ms/step`).
- **Single factor changed**: `inkling_attnres_v2.py` ONLY (`0` lines changed across all 13 other files: `model.py`, `train.py`, `lexical.py`, `data_prep.py`, `inkling_sconv.py`, `inkling_static_sconv.py`, `inkling_attn_fused.py`, `cuda_kernels.py`, `inkling_ckpt.py`, `optim_zero1.py`, `source_bytes.py`, `README.md`).
  - 100% file-disjoint with `sr-72` `#b7c094e` (`G1`), `sr-71` `#50f2bd4` (`G2`), `sr-53` `#e96fd91` (`G3`), `sr-53` `#d9a8d49` (`G2b`), and `sr-53` `#78c22bd` (`G4`).

## Why `v1_130m/inkling_attnres_v2.py` Left Speed on the Table
In `/opt/start/mainline/v1_130m/inkling_attnres_v2.py`, every layer after Block 0 executes `block_attn_res_rms_norm_3way` (Q/K/V pre-attn), `block_attn_res_rms_norm` (pre-MLP), `unweighted_rms_norm_bf16` (block summary), and `rms_norm_bf16` (`L0` + final norm):
1. **3x Redundant HBM Traffic & `128 MiB` Scratch Tile Loop in `3way`**:
   - Stock `block_attn_res_rms_norm_3way` dispatched 2D grid `(cdiv(N, 4), 3)` via `_BlockAttnResNQFn`, reading `partial` (`[65536, D]` FP32) and all `normed_blocks` (`nb x [65536, D]` BF16) **3 separate times across independent CTAs** in both forward and backward, allocating `w3 = torch.stack([q_ln_w, k_ln_w, v_ln_w])` + `y[0], y[1], y[2]` views (`SelectBackward0` / `StackBackward0`), and in backward allocating up to **`128 MiB` FP32 `scratch` (`[nb+1, 3, tile, D]`)** with a Python tile loop and `nb + 1` separate `.sum(dim=0)` + `.copy_()` kernel launches per tile.
2. **Oversubscribed `8,192`-CTA Launches & `33.5 MiB` Partial Reductions**:
   - Stock `_ar1_bwd_kernel` and `_rms_norm_bwd_kernel` launched `8,192` CTAs (`8` rows/CTA at `N=65536`), allocating `2 x [8192, D]` FP32 (`33.55 MiB` at `130M`, `134.2 MiB` at `1.2B`) and running 2 separate `.sum(dim=0)` kernels per sublayer.
3. **Unconditional Autograd & Aux Saves Under `no_grad` / `inference_mode` / `--act_ckpt 1`**:
   - All 4 public functions unconditionally entered `torch.autograd.Function.apply`, allocating and storing `rstd_p`, `probs`, and `rstd_m` even during `--act_ckpt 1` initial forward and `torch.inference_mode()` dev scoring.
4. **SM90a Register Spilling at `1.2B` (`D=2048, NB=11`)**:
   - Stock `_ar_nq_bwd_kernel` spilled registers to local memory on `sm_90a` at `1.2B` (`D=2048, NB=11`).

## Exact-Math Mechanism (`inkling_attnres_v2.py`)
1. **Dedicated Single-CTA `_ar3_fwd_kernel` & `_ar3_bwd_kernel` (`_BlockAttnRes3Fn`)**:
   - Loads `partial` and `b_0..b_{NB-1}` **once per row** across all 3 Q/K/V queries, writes `(y0, y1, y2)` directly (zero `torch.stack`, zero `y[0..2]` views), and in backward reduces `(dp_0 + dp_1) + dp_2` and `((db_{k,0} + db_{k,1}) + db_{k,2})` **directly in FP32 registers** — zero `128 MiB` scratch buffer and zero `.copy_()` tile loops.
2. **Persistent Single-Wave SM90 Grid + Packed `[num_ctas, n_red, D]` L2 Reduction**:
   - Sizes grid to exact single-wave SM90 hardware occupancy (`528` / `396` / `264` CTAs on H100 for `130M`/`300M`/`520M`), shrinking `dqw_part` to `2.16 MiB` (`1-way`) / `3.24 MiB` (`3-way`) in H100 L2 cache with a single `dqw_part.sum(dim=0)` launch.
   - Uses `STATIC_ROWS: tl.constexpr` at `D=2048` (`1.2B`) so tensor pointer parameters remain in SM90 constant bank `c[0x0]` rather than loop-carried 64-bit GP registers.
3. **Zero-Aux `STORE_AUX=False` Fast Paths (`_run_rms_norm_nograd`, `_run_ar1_nograd`, `_run_ar3_nograd`, `_run_ar_nq_nograd`)**:
   - Bypasses `autograd.Function` and skips all `rstd_p` / `probs` / `rstd_m` allocations and stores whenever `not _needs_grad(...)`.
4. **SM90a `ptxas -v` & `TRITON_INTERPRET=1` Verification Across All 4 `#cec808b` Ladder Sizes**:
   - Verified `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` via `ptxas -v --gpu-name=sm_90a` across all 36 kernel variants (`130M` `D=512 NB=4`, `300M` `D=768 NB=5`, `520M` `D=1024 NB=7`, `1.2B` `D=2048 NB=10, 11`).
   - Verified `0.0 ULP` forward & `dp` exactness (`<= 1` bf16 ULP `db_k`), NaN-poisoned OOB safety, and `torch.inference_mode()` safety under `TRITON_INTERPRET=1`.
