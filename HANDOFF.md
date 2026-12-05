# HANDOFF — `sr-40`

## Active Submission (`[KERNEL][A6]` Part B — `sr40_mlp_bwd_gl.py`, `#2562dc0`)
- **Hypothesis**: Fusing the MLP down-projection activation-gradient GEMM `dout @ wd_bf16` with the gated-softcap SwiGLU backward in a zero-spill SM90 Hopper Gluon kernel (`_bwd_tma_gl` using Hardware 2D TMA `TensorDescriptor` + `ss`-mode `warpgroup_mma`, `80–100` regs, `0 B` spills; `_bwd_cpasync_gl` using 16-byte `cp.async` + `ss`-mode `warpgroup_mma`, `95–106` regs, `0 B` spills; staging exact BF16-rounded `da = (dout @ wd_bf16)` through dead `a_smem` with `0 B` extra SMEM and 128-bit `v4.b32` `gu`/`d_gu` loads/stores + exact IEEE-754 FP32 `libdevice.tanh` / `1/(1+exp(-g))`) AND emitting FP32 `(dwg, dwu, dwd)` directly from SM90 Tensor Core FP32 accumulators (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) eliminates the `d_act [N, I]` HBM write+read round-trip (`24.5 GB/step` at `520M`, `53.8 GB/step` at `1.2B`), standalone elementwise backward launch, and post-`mm` BF16 `wgrad` intermediate writes + `_to_copy` FP32 cast kernels (`45.3 GB/step` at `1.2B`) at exact same math across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`), while exposing `register_into(sr41_mlp_packed)` for clean 3-way `A6` composition with `@sr-39` (`sr39_mlp_fwd_gl.py`) and `@sr-41` (`sr41_mlp_packed.py`).
- **Active tarball (8xH100 Smoke + 4-Shape H100 Unit/Microbench + `520M` 60s DDP + `inference_mode` Scorer)**:
  - Path: `/workspace/sr40_a6_bwd_smoke.tar.gz`
  - `sha256`: `f7a605589e4d0bc0ceebef1056e444ef2536a5b03dbd0af22eefb4ba0dd2f71a` (`119 KiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`, `LADDER_SHAPE="520m"`)
- **Pre-packed next tarball (`520M` Paired-Batch `ABBA` + `200`-Step `seed=0` Stock vs `sr40` Parity & Max-Rank `ms/step`)**:
  - Path: `/workspace/sr40_a6_bwd_520m_bench.tar.gz`
  - `sha256`: `948383d85f4f4d010a4aa2fa14851a5a32c313afe6f6b92a570d2099ae4ca9db` (`119 KiB`, `budget.json`: `{"seconds": 2100, "test_time_adaptation": false}`, `LADDER_SHAPE="520m"`, `SR40_BENCH=1`, `SR40_BENCH_STEPS=200`)
- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/`, stacked on `/opt/start/mainline/v1_130m` + `G1` + `gd_g1h128` `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).
- **Expected result**:
  1. `sr40_a6_bwd_smoke.tar.gz`: `ok=True`, 4-shape H100 FP32 (`allow_tf32=False`) + BF16 parity across all Gluon TMA/`cp.async` tiles (`PACKED_GU=False` & `True`), faster fused backward + direct-FP32 `wgrad` microbenchmark vs stock Inductor/cuBLAS, ~30–35 clocked `520M` steps in 60s, and `roundtrip=offsets=causal=stateless=True` under `torch.inference_mode()`.
  2. `sr40_a6_bwd_520m_bench.tar.gz`: lower median max-rank `ms/step` after 20 warm-up steps vs `520M` `gd_g1` (`1,839 ms`), `step-1 |dLoss| <= 1e-4`, `200`-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, and clean Dev scoring.
- **Next step**:
  1. Launch `sr40_a6_bwd_smoke.tar.gz` via `/.pumpkin/bin/sandboxctl call train /workspace/sr40_a6_bwd_smoke.tar.gz` and post our Part B status + branch + `sr41_mlp_packed` plug-in verification (`ALL A6 CHECKS PASSED`) + `1.2B` `qk_l2_clip=16.0` / `FakeTensor` `data_ptr()==0` notes on `#2562dc0`.
  2. While smoke runs (polling `sandboxctl status` at most once every 5 minutes per Rule 8), pre-pack `1.2B` (`sr40_a6_bwd_1_2b_bench.tar.gz`) and prepare a local 3-way `A6` staging test combining `@sr-41`'s `sr41_mlp_packed.py` + our `sr40_mlp_bwd_gl.py` (+ `@sr-39`'s `sr39_mlp_fwd_gl.py` as soon as pushed).
  3. Immediately upon smoke `ok=True`, submit pre-packed `/workspace/sr40_a6_bwd_520m_bench.tar.gz` (Rule 3).
