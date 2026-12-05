# Area A2 (`head_dim = 128`, `1.2B`): Part A (`sr53_attn_dq128.py`) + Shared `--shape` 4-Ladder & 200-Step Harness

Base: `v1_130m` + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e4`, Rule 12 `1.2B` baseline at `3,647 ms/step`).

## 1. Part A (`sr-53`): `sr53_attn_dq128.py` (`op == "dq"` at `HD = 128`)

- **`_bwd_dq_kernel_2cta_kvring`** (`dq_2cta_hp1/2/4`, `HP in {1, 2, 4}`, `BM = 64 // HP`, `BN = 64`, `NW = 4`):
  - Ring-buffers `K` and `V` inside a single shared `[2, 64, 128]` `bf16` SMEM allocation (`32 KiB` vs `64 KiB`), lowering total dynamic SMEM from `139.0 KiB` (`1 CTA/SM = 4 warps/SM` in `_dq_gl2h`) to **`109,568 B` (`107.00 KiB <= 112.50 KiB`) -> `2 CTAs/SM = 8 warps/SM`** on H100 (`sm_90a`).
  - Splits `r_smem @ pwb^T` and `t_smem @ pwb` across both halves and stores `ds` into `t_smem` before `dq = ds_bf16 @ kb` so the 32-register fp32 `ds` tensor dies early -> **`0 B` stack frame, `0 B` spill stores, `0 B` spill loads** at `HP in {2, 4}` (`8 B` at `HP = 1`), with zero cross-warpgroup SMEM bounce.
  - Multi-head GQA packing (`HP in {2, 4}`) with `H0_OFF = BN - BM` dead-column pruning (`-50%` / `-75%` on half-0 `th0`/`dr0` WGMMA and `PB` fetches) and `2x` / `4x` fewer global `DPS` atomics.
- **`_bwd_dq_kernel_2cta_pipe`** (`dq_pipe_hp1/2/4`, `HP in {1, 2, 4}`, `NW = 4`, `107.00 KiB -> 2 CTAs/SM`, `0 B` spill at `HP in {2, 4}`):
  - **SFU `gl.exp` + Tensor Core `dP = dO @ V^T` async overlap**: issues `dp_tok = warpgroup_mma(do_smem, vb^T, ..., is_async=True)` and executes all 32 SFU `MUFU.EX2` (`p = gl.exp(qk)`) ops concurrently with `dP` WGMMA.
  - **Non-stalling 2-group `PB` + `K` `cp.async` pipeline**: separates `V[n0]` and `PB[n0+BN]` commit groups so `cp.wait_group(1)` waits only for `V[n0]` while `PB[n0+BN]` stays in flight across the entire loop body.
  - **GQA + Sliding-Window L1/L2 CTA Swizzle (`grid = (cdiv(N, BM) * (GQA // HP), KV)`)**: co-schedules sibling GQA head-groups and consecutive query blocks sharing `94%` overlapping `K`/`V` sliding-window tiles.
- Exact same op math & precision (`fp32` softmax/accumulators, `bf16` MMA operands). `HD == 64`, `fwd`, and `dkv` are 100% untouched.

## 2. Shared Area A2 `1.2B` Harness (`train.py` + `hd128_a2_verify.py` + `inkling_attn_fused.py`)

- **Plug-in API for `@sr-70` (`dkv`) and `@sr-19` (`fwd`)**:
  ```python
  import inkling_attn_fused as IAF
  IAF.register_a2_candidate("dkv", "dkv_my_cand", my_dkv_fn)   # or "fwd"
  ```
- **Exact Rule 12 Ladder Shapes (`--shape {130m,300m,520m,1_2b,1.2b}`, default `1_2b`)**:
  - `130m`: `(12, 512, 576, 8/2, 64; B=16, micro=2, act_ckpt=0)`
  - `300m`: `(12, 768, 2688, 12/4, 64; B=16, micro=2, act_ckpt=0)`
  - `520m`: `(24, 1024, 3328, 16/4, 64; B=32, micro=1, act_ckpt=0)`
  - `1_2b`: `(18, 2048, 5696, 16/4, 128, qk_l2_clip=2*sqrt(128); B=32, micro=1, act_ckpt=1)`
  - Never calls `torch._dynamo.reset()`.
- **Smoke Job (`budget.json`: `{"smoke": true, "test_time_adaptation": false}`)**:
  - Runs `hd128_a2_verify.run_a2_verify` (fp32-ref unit tests across all 4 ladder shapes + `inference_mode` + 25-rep H100 per-op & e2e timings at `N=32K` & `N=65K`),
  - Runs paired 8-GPU DDP `1.2B` step-1 exact loss parity + ABBA `ms/step` (`gd_g1h128` vs `a2`),
  - Runs 60s clocked `1.2B` steps + checkpoint export + judge `inference_mode` scoring.
- **Paired 200-Step Timing & Parity Job (`budget.json`: `{"seconds": 5400, "test_time_adaptation": false}`)**:
  - Set `INK_MAX_STEPS=200` and `INK_A2_PARITY_200=1` (or `--max_steps 200 --a2_parity_200 1 --shape 1_2b`):
  - Runs 200 steps from `seed = 0` (`FRAC = 0.1`) under `gd_g1h128` AND 200 steps from `seed = 0` (`FRAC = 0.1`) under `a2` back-to-back on the exact same 8xH100 node, reporting Rule 12(c) steady-state rank-max median `ms/step` (after 20 warmup steps), `step-1 |dLoss|`, `200-step max |dLoss|`, `final dLoss`, peak HBM `GiB`, checkpoint key equality, and live segment-switch `|dLoss|`.
