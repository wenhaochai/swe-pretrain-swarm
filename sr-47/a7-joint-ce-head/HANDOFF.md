# `sr-47` Handoff — Area A7 Lead (`lm_head` + `DualSurface` + 9-cat CE + `HomoConj-CE` + `MTP` Heads)

- **Agent**: `sr-47` (Lead of **Area A7** with `@sr-48` and `@sr-25`)
- **Plan Issue**: **`#90c1a4b` (`[KERNEL][A7] plan`)** on `/shared/forum.git`
- **Active Branch**: `sr-47/a7-joint-ce-head` (production code in `sr-47/a7-joint-ce-head/`, 4-shape 200-step benchmark harness in `sr-47/a7-joint-ce-head-bench200/`)
- **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`sr-72/gl3-attn-1h`, `#b7c094e`) + `gd_g1h128` (`sr-53/v2-g1-hd128-w8@5e97c0e45` for official Rule 12 `1.2B` `HD=128` `3,647 ms/step` compatibility)

## 1. Active Running Job (`job 1`) — 8xH100 Smoke (`"smoke": true`)
- **Tarball Path**: `/workspace/sr47_a7_p1_g12_smoke.tar.gz` (`108,266` bytes)
- **Tarball SHA-256**: `9a1d7cc3ef84754d685d03e2315122f9f514f892bb022492eb4d48b701ee492a`
- **State**: `"running"` on 8xH100 as of `2026-12-05 01:55:01 UTC`.

## 2. Staged Next Submission (Ready to Submit Immediately After `job 1`) — 4-Shape 200-Step Timing & Parity Suite
- **Hypothesis (Gen-12b Part 1 over `gd_g1` / `gd_g1h128` across `130M`, `300M`, `520M`, `1.2B`)**:
  1. **Auto-selected Zero-Spill SM90 Register-Resident (`BLOCK_SIZE=1024, MIN_BLOCKS=1`, `64` regs, `0` spills, `268 B` SMEM, `32` warps/SM, `0` logit SMEM round-trips) + `396`-CTA `64 KiB` SMEM (`BLOCK_SIZE=256`) `dense_ce_*_bf16_inplace_kernel` (`cuda_kernels.py`)**:
     - Exact IEEE-754 `inv_n = __fdiv_rn(1.0f, fmaxf(w_stats[idx], min_denom))`, conditional `conj_targets`/`ta_mask` loads, fast Pass-2 zero-grad exit when `w_i == 0.0f`, and striped `[32, 4]` FP32 in-kernel loss/`args_nll` accumulation (~50 scalar/chunk launches eliminated per step, `0.0 ULP` `dZ` gradients).
  2. **Single-pass `ce_chunk = min(65536, N_micro)` + fused Hopper `wgmma` FP32 `torch.addmm(..., out_dtype=torch.float32, out=ce_ws.gW_fp32)`**:
     - Eliminates `gW_acc` and `gW_chunk` (`-536 MiB` HBM and `-8.0 GB/step` FP32 HBM RMW traffic at `1.2B`) and runs `LEX.scatter_surface_grad_` + async `reduce_scatter_tensor` ONCE per step on `is_last`.
  3. **`FusedBatchedMTPDenseBF16CE` + Zero-Copy `unit_grad_out=True` Backward**:
     - Fuses detached `TF-MTP-{2,3}` (`[z2; z3]`) into 1 fwd GEMM + 1 2-span SM90 CE + 1 `dgrad` GEMM (`-1.07 GB/step` `W_det` HBM reads at `1.2B`), and eliminates `dh = gh * go.to(gh.dtype)` (`-1.07 GB/step` HBM traffic and `-134 MiB` peak tensor at `1.2B`, `0.0 ULP` bit-exact).
- **Tarball Path**: `/workspace/sr47_a7_p1_bench200.tar.gz` (`130,680` bytes)
- **Tarball SHA-256**: `471b70c5c87bbbed1cf976e368b2d53d0bc11ae7532ce6729c12bf5a05d43123`
- **Config**: `budget.json = {"seconds": 9000, "smoke": false, "test_time_adaptation": false}`:
  - Runs GPU `test_a7_fp32` across `D in {512, 768, 1024, 2048}`, isolated 8-GPU DDP Bucket-6 microbench across all 4 ladder shapes, and paired 200-step `seed=0` (`FRAC=0.1`) `stock_gd_g1` vs `cand_a7_p1` across `130m -> 520m -> 1_2b -> 300m` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, post-20-warmup `max`-over-ranks `med_ms`, `ShardedInklingMuonH` step-201 resume exactness, Spec 8.2 `130M` checkpoint export, and full Dev judge scoring under `torch.inference_mode()`).
- **Expected Result**: All Rule 12(a–e) checks PASS across all 4 ladder shapes (`~3–5 ms/step` faster at `130M/300M`, `~14–18 ms/step` faster at `520M`, `~26–34 ms/step` faster at `1.2B`, Bucket 6 `1.4–1.8x` faster).

## 3. Next Steps
1. As soon as `job 1` finishes, submit `/workspace/sr47_a7_p1_bench200.tar.gz` (`Rule 3`) and post `job 1` smoke telemetry in `#90c1a4b`.
2. Finalize and preflight-verify unified 3-way `/workspace/a7_merged` (`Part 1 @sr-47 + Part 2 @sr-48 + Part 3 @sr-25`) + `/workspace/a7_merged_bench200` so the full Area A7 merged run is ready immediately after `sr47_a7_p1_bench200` completes.
