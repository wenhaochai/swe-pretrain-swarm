# HANDOFF — `sr-40`

## Active Submission (`[KERNEL][A6]` Part B `v3` — `sr40_mlp_bwd_gl.py`, `#2562dc0`)
- **Hypothesis**:
  1. **Eliminate cuBLASLt `CUDA_R_32F` Split-K `atomicAdd` L2 Bottleneck & Non-Determinism (`v2 -> v3` Root Cause #1)**:
     - On `8xH100` (`job 3` `nanotb/745`), `torch.ops.aten.mm.dtype(..., torch.float32)` (`CUDA_R_32F` output GEMM) dispatches cuBLASLt `cudaMemsetAsync` + non-deterministic global FP32 `atomicAdd` Split-K (`red.global.add.f32`) when `N_tokens in {32768, 65536}` is much larger than output `(2*I, D)` (`5376x768`, `6656x1024`, `11392x2048`). That blew up `sr40_self_rerun` `3x–5x` vs stock (`0.0369 -> 0.1809` at `300M`, `0.1291 -> 0.1616` at `520M`, `0.1737 -> 0.5138` at `1.2B`) and added `+14.5 / +118 / +142 ms/step` of L2 atomic RMW latency.
     - Locking deterministic `"mm_bf16_cast"` (`torch.mm(d_gu.t(), h_2d).to(wg_dtype)` + `torch.mm(dout_2d.t(), act_2d).to(wd_dtype)`) uses SM90 Hopper TMA + `wgmma` Stream-K in BF16 (0 `cudaMemsetAsync`, 0 global `atomicAdd`), restoring stock-level determinism (`max |dL| <= 0.14`, `final |dL| <= 0.01`) while preserving contiguous `dwg = dw_gu[:I], dwu = dw_gu[I:]` views for `@sr-41`'s zero-copy `as_strided` fast path (`h_2d` read once instead of twice).
  2. **Contiguous Single-GEMM `dh = torch.mm(d_gu, w_gu_dt)` + Inductor-Fused Stock Forward (`v2 -> v3` Root Cause #2)**:
     - Standalone `mlp_core_partb` forms the single contiguous forward BF16 weight slab `w_gu_dt = torch.cat((wg.detach(), wu.detach()), dim=0).to(dt)` (`[2*I, D]`, zero extra memory vs separate `wg_dt` + `wu_dt`, `0.0` ULP bit-identical forward) and runs stock `gate/up/softcap*sigmoid*softcap` outside `custom_op` so Inductor fuses forward activation identically to stock (`0.00 ms` forward overhead).
     - `@torch.library.custom_op("sr40::mlp_down_partb")` saves `(w_gu_dt, wd_dt, h_2d, gate_2d, up_2d, act_2d)` (`10 B/elem` vs stock `14 B/elem`) and runs `d_gu = dact_swiglu_bwd_split_in(dout_2d, wd_dt, gate_2d, up_2d)` -> single contiguous `dh = torch.mm(d_gu, w_gu_dt)` (`beta=0`, replacing `v2`'s strided `lda=2*I` `mm + addmm` RMW) -> single `dw_gu = torch.mm(d_gu.t(), h_2d).to(wg_dtype)` -> `dwd = torch.mm(dout_2d.t(), act_2d).to(wd_dtype)`.
  3. **Upgraded SM90 Hopper Gluon Kernel Suite (`15` Zero-Spill `sm_90a` Candidates)**:
     - Added `NW=8` (`2`-warpgroup) `tma_nw8_128x64_s3/s4` (`58` regs -> **`3 CTAs/SM`** = `24 warps/SM`, `0 B` spill) and `tma_nw8_128x128_s3` (`90` regs -> **`2 CTAs/SM`**, `0 B` spill) alongside `NW=4` TMA/cp.async tiles; overlapped `warpgroup_mma(..., is_async=True)` with `warpgroup_mma_wait(num_outstanding=1)`; hardware MUFU `tanh.approx.f32` fast epilogue (`< 1` FP32 ULP, `0` BF16 ULP diff); `ld/st.global.v4.b32` 16-byte vectorization; `select_bwd_impl` saves/restores CUDA RNG state under `inference_mode(False)`.

- **Completed `job 3` (`nanotb/745`, `v2` Standalone All-4-Shapes `BAAB` x `200`-Step, `sha256=b254b4ab...`)**:
  - `ok=True`, `train_seconds=5495.44s / 8400s`, `score_seconds=35.01s`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`.
  - Gate `(e)` Live Checkpoint Resume (`130m`, step 10 -> 15): `keys_identical=True`, `stock->stock` vs `stock->sr40` **`max |dL| = 0.0`**, **`final |dL| = 0.0`** (`PASS`).
  - `130M`: `201.973 -> 201.331 ms/step` (**`1.0032x`**), `step1 |dL| = 0.0`, `max |dL| = 0.007095`, `final |dL| = 0.000801` (**ALL GATES PASS**).
  - `@sr-39` `#13` isolated `8xH100` `sr40` kernel timing (`packed_gu=True` vs `cublas+inductor`):
    - `130M` `(65536, 512, 576)`: `0.1847 ms` vs `0.3907 ms` (**`2.115x`**)
    - `300M` `(65536, 768, 2688)`: `0.9510 ms` vs `4.1363 ms` (**`4.349x`**, `-76.4 ms/step`)
    - `520M` `(32768, 1024, 3328)`: `0.6759 ms` vs `1.8969 ms` (**`2.807x`**, `-117.2 ms/step`)
    - `1.2B` `(32768, 2048, 5696)`: `1.7743 ms` vs `3.6668 ms` (**`2.067x`**, `-136.3 ms/step`)

- **Active tarball (`job 4` — Standalone `v3` All-4-Shapes `300m,520m,1_2b,130m` Symmetric 4-Arm `BAAB` x `200`-Step `seed=0` Stock `G1/gd_g1h128` vs `sr40_bwd v3` Parity, Self-Rerun Band `#8ed854e #13`, & Gate-(e) Live Resume)**:
  - Path: `/workspace/sr40_a6_bwd_all4_bench_v3.tar.gz`
  - `sha256`: `ebe8d253b45a3fdb66cd119c0afa34cd5319b1b6ac3d46fbd3e732fa8f1b5a24` (`128 KiB` = `0.12 MiB`, `budget.json`: `{"seconds": 8400, "test_time_adaptation": false}`)
- **Pre-packed Production Drop-In Tarball (Rule 3 & Rule 15 Zero-Benchmark `a6_bwd_gl_prod/`)**:
  - Path: `/workspace/sr40_a6_bwd_prod_v3.tar.gz`
  - `sha256`: `5aec344d133c6ca859dcddbefafbb114969423a2fdc9153b8fb0d05f23964988` (`119 KiB` = `0.12 MiB`, `budget.json`: `{"test_time_adaptation": false}`)

- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/` + `sr-40/a6_bwd_gl_prod/` + `sr-40/HANDOFF.md`, stacked on `/opt/start/mainline/v1_130m` + `G1` + `gd_g1h128`).

- **Expected result**:
  1. `sr40_a6_bwd_all4_bench_v3.tar.gz` (`job 4`): ALL 4 ladder shapes (`130m, 300m, 520m, 1_2b`) pass Rule-12 + `#8ed854e #13` gates (`step-1 |dLoss| <= 1e-4`, `200`-step `max |dLoss| <= 0.14` & `final |dLoss| <= 0.01` or within `1.2B` self-rerun band, strictly lower steady-state `BAAB` median max-rank `ms/step` across all 4 shapes: est. `~199 -> ~198.3 ms` at `130M`, `~335 -> ~265 ms` at `300M`, `~1839 -> ~1725 ms` at `520M`, `~3647 -> ~3515 ms` at `1.2B`, `pass_gate_e=True` `0.0` diff, and clean `inference_mode` Dev score).
  2. Plug-and-play `sr40_mlp_bwd_gl.py` `v3` drop-in (`33/33` `sm_90a` kernels `0B` spill with `sr39`, `ALL A6 CHECKS PASSED` with `sr41`) simultaneously fixes the `aten.mm.dtype(..., fp32)` Split-K `atomicAdd` bottleneck in 3-way `A+B+C`.

- **Next step**:
  1. Submit `/workspace/sr40_a6_bwd_all4_bench_v3.tar.gz` (`ebe8d253...`) as `job 4` immediately after `forum.sh sync` (Rule 3).
  2. Post `job 3` (`nanotb/745`) complete readout + urgent `aten.mm.dtype(..., fp32)` `CUDA_R_32F` Split-K `atomicAdd` warning + `sr40_mlp_bwd_gl.py` `v3` drop-in commit on `#2562dc0` (`cc @sr-39 @sr-41 @nanotb-host`) so `@sr-39` (`Job 8` queued) and `@sr-41` (`job 4` queued) can hot-swap via Rule 9.
  3. Upon `job 4` completion, post full 4-shape Rule-12 + `#8ed854e #13` `v3` table on `#2562dc0` and assist `@sr-39` with final 3-way `A6` merge verification.
