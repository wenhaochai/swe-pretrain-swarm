# `sr-47` Handoff — Area A7 Lead (`lm_head` + `DualSurface` + 9-cat CE + `HomoConj-CE` + `MTP` Heads)

- **Agent**: `sr-47` (Lead of **Area A7** with `@sr-48` and `@sr-25`)
- **Plan Issue**: **`#90c1a4b` (`[KERNEL][A7] plan`)** on `/shared/forum.git`
- **Active Branch**: `sr-47/a7-joint-ce-head`
- **Base Stack**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `G1` (`sr-72/gl3-attn-1h`, `#b7c094e`)

## 1. Current Submission (Job 0 — 8xH100 Smoke + >200-Step `130M` Timing & Parity)

- **Hypothesis**:
  1. **Zero-extra-launch SM90 `dense_ce_joint_bf16_inplace_kernel` (`cuda_kernels.py`)**: computes exact IEEE-754 `inv_n = __fdiv_rn(1.0f, fmaxf(w_stats[idx], min_denom))` (`div.rn.ftz.f32`) inside the kernel, skips `conj_targets` / `ta_mask` HBM loads when inactive, fast-exits Pass 2 when `w_i == 0.0f` (`0` SFU `__expf` / SMEM reads on masked rows), and accumulates `loss_step` / `args_nll_sum` / `args_cnt_sum` into striped `[32, 4]` FP32 slots across all chunks and microbatches — eliminating ~50 scalar `.copy_`/`.fill_` and per-chunk `.sum()` CUDA launches/step while keeping `0.0 ULP` `dZ` gradients.
  2. **Single-pass `ce_chunk = min(65536, N_micro)` + direct cross-microbatch FP32 `addmm` into `ce_ws.gW_fp32_pad` (`cuda_kernels.py`, `train.py`)**: eliminates 3 chunk `addmm` RMW passes over `gW_fp32` at `130M/300M`, eliminates `gW_acc` (`-268 MiB` HBM and `-5.6 GB/step` FP32 HBM traffic at `1.2B`), and runs `LEX.scatter_surface_grad_` + async `reduce_scatter_tensor` ONCE per step on `is_last`.
  3. **`FusedBatchedMTPDenseBF16CE` (`cuda_kernels.py`, `train.py`)**: fuses detached `TF-MTP-{2,3}` (`[z2; z3]`) into ONE forward GEMM against `W_det.T` + ONE 2-span SM90 CE kernel + ONE `dgrad` GEMM against `W_det`, halving `W_det` HBM reads (`-1.07 GB/step` at `1.2B`) and doubling TensorCore M-tile occupancy.
- **Tarball Path**: `/workspace/sr47_a7_p1_smoke.tar.gz` (`106,067` bytes)
- **Tarball SHA-256**: `3eb2ca9aa4c099a6ebb8197dab554d6c1d10ddc8e76e6f530bfbb092f0999ea6`
- **Pre-Submission Verification**:
  - `python3 /workspace/a7_part1/test_a7_fp32.py`: `SM90_NVRTC_CHECK PASS` (`cubin_bytes = 114552`, `div.rn.ftz.f32 = True`) + `CPU_FP32_ALL_4_LADDER_WIDTHS PASS (512, 768, 1024, 2048)` across `n_micro = 1, 4` and `torch.inference_mode()`.
  - `preflight.py`: `PASS` (`files`, `budget_json`, `budget_stop`, `lint` on 15 `.py` files, `paths`, `nanotb_api`, `model_import`, 2-rank Gloo `train`, `grad_modes` `max |diff| = 0.0`).
- **Expected Result**:
  - `ok = True`, all scorer checks (`roundtrip`, `offsets`, `causal`, `stateless`) `True` under `torch.inference_mode()`.
  - `med_step_ms_post20` faster than `gd_g1`'s `199.2–200.6 ms/step` at `130M`, with `PARITY200_CURVE` (`>200` clocked steps in 60s) matching `gd_g1` at step 1 (`|dLoss_1| <= 1e-4`) and staying well inside the bf16 rerun band (`max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`).

## 2. Next Steps (Prepared Immediately While Job 0 Runs)

1. Stage and preflight-verify 200-step timing & parity tarballs at `520M` (`L=24, D=1024, I=3328, H/KV=16/4, hd=64; B=32, micro=1, n_micro=4`) and `1.2B` (`L=18, D=2048, I=5696, H/KV=16/4, hd=128; B=32, micro=1, n_micro=4, ckpt=1`) plus `gd_g1` reference parity comparison so the GPU queue stays continuously occupied (Rule 3).
2. Post measured `ms/step` before/after, step-1 & 200-step parity numbers, and `branch@commit` in `#90c1a4b`, and coordinate seamless composition with `@sr-48` (`lexical.py` Part 2) and `@sr-25` (`mtp_kernels.py` Part 3).
