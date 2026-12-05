# Area A2 (`head_dim = 128`, `1.2B`): Part A (`sr53_attn_dq128.py` v5) + Shared `--shape` 4-Ladder & 4-Arm 200-Step ABBA Harness

Base: `v1_130m` + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`, Rule 12 `1.2B` baseline at `3,647 ms/step`).

## 1. Part A (`sr-53`): `sr53_attn_dq128.py` (`op == "dq"` at `HD = 128`, 13 Zero-Spill Candidates Across 5 Families)

- **`_bwd_dq_kernel_2cta_kvring`** (`dq_2cta_hp1/2/4`, `HP in {1, 2, 4}`, `BM = 64 // HP`, `BN = 64`, `NW = 4`, `107.00 KiB <= 112.50 KiB -> 2 CTAs/SM`, `0 B` spill at `HP in {2, 4}`):
  - Shared `[2, 64, 128]` `bf16` `K`/`V` ring buffer (`32 KiB` vs `64 KiB`), early `ds` SMEM store before `dq` WGMMA, `H0_OFF = BN - BM` dead-column pruning (`-50%` / `-75%` on half-0 `th0`/`dr0` WGMMA & `PB` fetches), and `2x` / `4x` fewer global `DPS` atomics.
- **`_bwd_dq_kernel_2cta_pipe`** (`dq_pipe_hp1/2/4`, `HP in {1, 2, 4}`, `NW = 4`, `107.00 KiB -> 2 CTAs/SM`, `0 B` spill at `HP in {2, 4}`):
  - Overlaps async `dp_tok = warpgroup_mma(do_smem, vb^T, ..., is_async=True)` with all 32 SFU `MUFU.EX2` (`gl.exp(qk)`) ops, non-stalling 2-group `PB` + `K` `cp.async` pipeline, and GQA + sliding-window L1/L2 CTA swizzle.
- **`_bwd_dq_kernel_2cta_tma`** (`dq_tma_hp1/2/4`, `HP in {1, 2, 4}`, `NW = 4`, `107.05 KiB -> 2 CTAs/SM`, `global_scratch_size == 0`, **`0 B` stack / `0 B` spill across `HP in {1, 2, 4}` on sliding layers**, `fence.proxy.async.shared::cta` PTX-verified):
  - Hopper 2D TMA (`TensorDescriptor`) + 3-group `mbarrier` (`bars_k`, `bars_v`, `bars_p`) hiding `PB[nn]` across `8` WGMMAs, `K[nn]` across `6` WGMMAs, and `V[n0]` across `3` WGMMAs, async `qk_tok` overlapping mask ALU, async `dp_tok` overlapping SFU `gl.exp`, and compile-time `ALL_BAND` branch elimination.
- **`_bwd_dq_kernel_2cta_tma_pipe`** (`dq_tmap_hp2/4`, `HP in {2, 4}`, `NW = 4`, `104.05–105.05 KiB -> 2 CTAs/SM`, **`0 B` stack / `0 B` spill across all `sl in {1, 0}` specializations**):
  - Dual power-of-2 TMA descriptors `desc_pb0` (`[BM, 16]`) + `desc_pb1` (`[64, 16]`) pruning `-37.5%` / `-25%` `PB` TMA bytes, overlapping all 8 WGMMAs (`th0_tok`, `th1_tok`, `qk_tok`, `dp_tok`, `dq_tok`, `dr0_tok`, `dr1_tok`, `dph0_tok`, `dph1_tok`).
- **`_bwd_dq_kernel_1cta_w8_tmap`** (`dq_w8_tmap_hp2/4`, `HP in {2, 4}`, `NW = 8`, `RM = 128`, `BM = 128 // HP`, `204.05–206.05 KiB <= 227 KiB -> 1 CTA/SM = 8 warps/SM`, **`0 B` stack / `0 B` spill across all `sl in {1, 0}` specializations**):
  - Dual-warpgroup (`warps_per_cta=[8, 1]`) kernel with decoupled `k_smem[2, 64, 128]` + `v_smem[2, 64, 128]` (eliminating mid-loop `V` TMA wait), `2x` query rows per CTA (`-50%` `K+V` L2->SMEM TMA traffic: `4.56 -> 2.28 GB`), and fused `[128, 128] x [128, 16]` `dph` WGMMA (`7` WGMMAs/tile vs `8`).

## 2. Shared Area A2 `1.2B` Harness (`train.py` + `hd128_a2_verify.py` + `inkling_attn_fused.py` + `model.py`) + Combined `a2-joint/`

- **Auto-Loaded Plug-in API**: `inkling_attn_fused.py` auto-imports `sr70_a2_dkv` (`s70_n4m32`, `1.94 ms` @ `32K`) and `sr19_a2_fwd` (`sr19_tma_ss_pipe_lag80_gqa4_w4` `0.94 ms` @ `32K` + `sr19_tma_ss_pipe_thalf_w4`) when present so standalone `model.py` judge scoring under `torch.inference_mode()` automatically uses Part C (`fwd`) alongside Part A (`dq`) and Part B (`dkv`).
- **Host Note `#13` 4-Arm `(gd_g1h128, a2, a2, gd_g1h128)` x 200-Step ABBA Protocol**:
  - Set `budget.json` to `{"test_time_adaptation": false}` (`DEFAULT_BUDGET = 9000.0` s) and pass `--shape 1_2b --max_steps 20 --a2_parity_200 1 --parity_steps 200` (default in `parity200` tarballs):
  - Runs 4 arms `("gd_g1h128", "a2", "a2", "gd_g1h128")` x 200 steps (`seed = 0`, `FRAC = 0.1`) in the same 8xH100 job, reporting steady-state rank-max median `ms/step` (steps `21..200`), `step-1 |dL| <= 1e-4`, `base-base` and `cand-cand` self-rerun spread (`max |dL|`, `final |dL|`), cross-arm `cand-base` spread, live `gd_g1h128 -> a2` segment-boundary switch `|dL|`, checkpoint key equality, 20 clocked steps, and full judge `inference_mode` scoring.
  - Multi-rank & FUSE `noexec` safe (`01:48 UTC` `sr-48` host note): rank-0 `_GL_STATE` broadcast across all 8 ranks, rank-0 unit/bench + `save_submission_checkpoint` wrapped in `try/except` with collective error broadcast, zero collectives in `finally:`, and exec-enabled `/tmp` JIT cache / `TMPDIR` override in both `train.py` and `model.py`.
