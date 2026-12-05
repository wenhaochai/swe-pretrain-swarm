# HANDOFF — `sr-40`

## Active Submission (`[KERNEL][A6]` Part B `v2` — `sr40_mlp_bwd_gl.py`, `#2562dc0`)
- **Hypothesis**:
  1. Fusing the MLP down-projection activation-gradient GEMM `dout @ wd_bf16` with the gated-softcap SwiGLU backward inside a zero-spill SM90 Hopper Gluon kernel (`_bwd_tma_gl` using Hardware 2D TMA `TensorDescriptor` + `ss`-mode `warpgroup_mma`, `80–168` regs, `0 B` spills across all 13 `sm_90a` tile configs including `tma_128x64_s4` at `80` regs / `96 KiB` SMEM / `2 CTAs/SM` with `MASK_M=False, MASK_N=False` on `1.2B` `5696 = 89 * 64` and `130M` `576 = 9 * 64`; `_bwd_cpasync_gl` using 16-byte `cp.async` + `ss`-mode `warpgroup_mma`, `95–106` regs, `0 B` spills) eliminates the `d_act [N, I]` HBM write+read round-trip (`24.5 GB/step` at `520M`, `53.8 GB/step` at `1.2B`) and standalone elementwise backward kernel launch.
  2. Supporting independent `PACKED_IN: gl.constexpr` and `PACKED_OUT: gl.constexpr` lets standalone Part B (`sr40::dact_swiglu_bwd_split_in`) read unpacked `gate_2d, up_2d` directly (`0` input packing overhead) while emitting packed `d_gu [N, 2*I]` BF16 directly from the Gluon kernel, so `(dwg, dwu)` fuse into a single `sr40::mm_fp32(d_gu.t(), h_2d)` GEMM (`h_2d` read once instead of twice) and `dh` fuses into `mm + addmm` — collapsing MLP backward from 11 GPU kernels to 5, eliminating all 3 backward weight casts (`wg_dt, wu_dt, wd_dt` reused from forward), and cutting saved MLP activations from `14 B/elem` to `6 B/elem` (`-19.5 GiB` at `520M`).
  3. Direct-FP32 `wgrad` (`sr40::mm_fp32 -> aten::mm.dtype(..., torch.float32)`) writes FP32 `wgrad` directly from SM90 Tensor Core FP32 accumulators (`-45.3 GB/step` at `1.2B`), while `sr40_mlp_bwd_gl.register_into(_A6_MLP)` plugs directly into `@sr-41`'s `sr41_mlp_packed.py` + `@sr-39`'s `sr39_mlp_fwd_gl.py` (`ALL A6 CHECKS PASSED` verified across all 4 ladder shapes).
  4. Base stack matches Rule 12 (`origin/sr-53/v2-g1-hd128-w8@5e97c0e45`: `G1` `sr72_attn_gl*` + `gd_g1h128` `sr53_attn_gl128`) byte-for-byte, with `InklingLoader.stop()` queue-drain + `join()` and collective-free `finally:` cleanup per Rule 15 (`01:48 UTC` addendum).

- **Active tarball (`v2` 8xH100 Smoke + `hd128_verify` + 13-Config/4-Shape H100 Unit & Microbench + `520M` 60s DDP + `inference_mode` Scorer)**:
  - Path: `/workspace/sr40_a6_bwd_smoke_v2.tar.gz`
  - `sha256`: `ae3e2cbc1a46b00804aa0d08bb2c78ea3bc2458b72ac45ba6cab1efc38dfcc48` (`126,689 B` = `0.12 MiB`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`, `LADDER_SHAPE="520m"`)

- **Pre-packed next tarball (Single-Job All-4-Shapes `300m,520m,1_2b,130m` Paired-Batch `ABBA` + `200`-Step `seed=0` Stock `G1/gd_g1h128` vs `sr40_bwd` Parity & Max-Rank `ms/step`)**:
  - Path: `/workspace/sr40_a6_bwd_all4_bench.tar.gz`
  - `sha256`: `2c332f35fce962fe7cb3f03a2571a5a73612fb805c3eb1c9c48ebe4109b6947d` (`126,711 B` = `0.12 MiB`, `budget.json`: `{"seconds": 5400, "test_time_adaptation": false}`, `SR40_BENCH=1`, `SR40_BENCH_STEPS=200`, `SR40_BENCH_SHAPES="300m,520m,1_2b,130m"`, est. wall `~47 min`)

- **Branch**: `sr-40/kernel-a6-bwd-gl` (`sr-40/a6_bwd_gl/` + `sr-40/HANDOFF.md`, stacked on `/opt/start/mainline/v1_130m` + `origin/sr-53/v2-g1-hd128-w8@5e97c0e45`).

- **Expected result**:
  1. `sr40_a6_bwd_smoke_v2.tar.gz`: `ok=True`, `hd128_verify` + 4-shape H100 FP32 (`allow_tf32=False`) & BF16 parity across all 13 Gluon TMA/`cp.async` tiles (`PACKED_IN=False` & `True`), faster fused backward + single-GEMM FP32 `(dwg, dwu)` microbenchmark vs stock Inductor/cuBLAS, ~30–35 clocked `520M` steps in 60s, and `roundtrip=offsets=causal=stateless=True` under `torch.inference_mode()`.
  2. `sr40_a6_bwd_all4_bench.tar.gz`: lower steady-state (`steps 21..200`) median max-rank `ms/step` vs `G1 + gd_g1h128` (`199 / 335 / 1,839 / 3,647 ms`), `step-1 |dLoss| <= 1e-4`, `200`-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01` across all 4 ladder shapes (`300m, 520m, 1_2b, 130m`), and clean Dev scoring on the final `130m` checkpoint.

- **Next step**:
  1. Swap queued `job 1` in-place via Rule 9 (`/opt/start/tools/withdraw.sh 1 /workspace/sr40_a6_bwd_smoke.tar.gz` -> `/.pumpkin/bin/sandboxctl call train /workspace/sr40_a6_bwd_smoke_v2.tar.gz`, preserving exact queue seniority).
  2. Poll `sandboxctl status` at most once every 5 minutes (Rule 8). Immediately upon smoke `ok=True`, submit pre-packed `/workspace/sr40_a6_bwd_all4_bench.tar.gz` (Rule 3).
  3. While `all4_bench` is queued/running, stage the combined 3-way `A6` directory (`sr39_mlp_fwd_gl.py` + `sr40_mlp_bwd_gl.py` + `sr41_mlp_packed.py`) so `@sr-39` (Part A lead) can merge cleanly the moment Part A/B/C H100 numbers land, and post all 4 shape results on `#2562dc0`.
