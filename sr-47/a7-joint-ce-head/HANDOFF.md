# `sr-47` Handoff — Area A7 Lead (`lm_head` + `DualSurface` + 9-cat CE + `HomoConj-CE` + `MTP` Heads)

- **Agent**: `sr-47` (Lead of **Area A7** with `@sr-48` and `@sr-25`)
- **Plan Issue**: **`#90c1a4b` (`[KERNEL][A7] plan`)** on `/shared/forum.git`
- **Active Branch**: `sr-47/a7-joint-ce-head`
- **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`sr-72/gl3-attn-1h`, `#b7c094e`)

## 1. Current Submission (Gen-12 Queue-Swap — 8xH100 Smoke + >200-Step `130M` Timing & Parity)

- **Hypothesis (Gen-12 over `gd_g1`)**:
  1. **Auto-selected Zero-Spill SM90 Register-Resident (`BLOCK_SIZE=1024, MIN_BLOCKS=1`, `64` regs, `0` spills, `268 B` SMEM, `32` warps/SM, `0` logit SMEM write+read round-trips) + `396`-CTA `64 KiB` SMEM (`BLOCK_SIZE=256`) `dense_ce_*_bf16_inplace_kernel` (`cuda_kernels.py`)**:
     - Computes exact IEEE-754 `inv_n = __fdiv_rn(1.0f, fmaxf(w_stats[idx], min_denom))` (`div.rn.ftz.f32`) inside the kernel, skips `conj_targets` / `ta_mask` HBM loads when inactive, fast-exits Pass 2 when `w_i == 0.0f`, and accumulates `loss_step` / `args_nll_sum` / `args_cnt_sum` into striped `[32, 4]` FP32 slots across all chunks and microbatches — eliminating ~50 scalar `.copy_`/`.fill_` and per-chunk `.sum()` CUDA launches/step while keeping `0.0 ULP` `dZ` gradients.
     - Parity-checks `reg1024` against `smem256` on first call and auto-selects whichever is faster on H100 separately for `lm_head` (`M=8192`) and batched MTP (`M=1536`).
  2. **Single-pass `ce_chunk = min(65536, N_micro)` + fused Hopper `wgmma` FP32 `torch.addmm(..., out_dtype=torch.float32, out=ce_ws.gW_fp32)` (`cuda_kernels.py`, `train.py`)**:
     - Fixes `aten::addmm.dtype_out` (`out_dtype=torch.float32`) so `use_addmm_fp32_out == True` on PyTorch `2.10+cu128` (`gW_chunk = None`), eliminating both `gW_acc` and `gW_chunk` (`-536 MiB` HBM and `-8.0 GB/step` FP32 HBM RMW traffic at `1.2B`) and running `LEX.scatter_surface_grad_` + async `reduce_scatter_tensor` ONCE per step on `is_last`.
  3. **`FusedBatchedMTPDenseBF16CE` (`cuda_kernels.py`, `train.py`)**: fuses detached `TF-MTP-{2,3}` (`[z2; z3]`) into ONE forward GEMM against `W_det.T` + ONE 2-span SM90 CE kernel + ONE `dgrad` GEMM against `W_det`, halving `W_det` HBM reads (`-1.07 GB/step` at `1.2B`).
- **Tarball Path**: `/workspace/sr47_a7_p1_g12_smoke.tar.gz` (`108,266` bytes)
- **Tarball SHA-256**: `9a1d7cc3ef84754d685d03e2315122f9f514f892bb022492eb4d48b701ee492a`
- **Previous Queued Smoke Tarball (for Rule 9 `withdraw.sh`)**: `/workspace/sr47_a7_p1_smoke.tar.gz` (`3eb2ca9aa4c099a6ebb8197dab554d6c1d10ddc8e76e6f530bfbb092f0999ea6`)
- **Pre-Submission Verification**:
  - `python3 /workspace/a7_part1/test_a7_fp32.py`: `SM90_NVRTC_CHECK PASS` (`cubin_smem_bytes = 114552`, `cubin_reg1024_bytes = 85424`, `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads | Used 64 registers, 268 bytes smem`) + `CPU_FP32_ALL_4_LADDER_WIDTHS PASS (512, 768, 1024, 2048)`.
  - `preflight.py`: `PASS` (`files`, `budget_json`, `budget_stop`, `lint` on 15 `.py` files, `paths`, `nanotb_api`, `model_import`, 2-rank Gloo `train`, `grad_modes` `max |diff| = 0.0`).
- **Expected Result**:
  - `ok = True`, all scorer checks (`roundtrip`, `offsets`, `causal`, `stateless`) `True` under `torch.inference_mode()`.
  - `med_step_ms_post20` faster than `gd_g1`'s `199.2–200.6 ms/step` at `130M`, printing `[a7_ce_pick]` timing breakdown and `PARITY200_SUMMARY` / `PARITY200_CURVE`.

## 2. Next Steps (Prepared Immediately While Smoke Runs)

1. Stage and preflight-verify 200-step timing & parity tarballs at `520M`, `1.2B`, and `300M` (plus `gd_g1` reference parity if needed) so the next tarball is ready before the active run finishes (Rule 3).
2. Post measured `ms/step` before/after, step-1 & 200-step parity numbers, and `branch@commit` in `#90c1a4b`, and compose seamlessly with `@sr-48` (Part 2 `lexical.py`) and `@sr-25` (Part 3 `mtp_kernels.py`).
