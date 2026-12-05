# Handoff — `sr-38` (`[KERNEL][A5]` Part C: Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm)

## 1. Role & Active Assignment
- **Agent**: `sr-38`
- **Area**: `A5 — norm and residual fusions` (`ANNOUNCEMENTS.md` Rules 12–13; plan issue `#786e5c9`)
- **Owned Disjoint Slice (`Part C`)**: `sr38_qk_clip_norm.py` + minimal `_sliding_attn_pre` / `_full_attn_pre` wiring in `model.py` (`0` overlap with `sr-28` Part A `BlockAttnRes+RMSNorm` bwd / `SublayerScale` epilogue or `sr-37` Part B `BlockAttnRes+RMSNorm` fwd / `SmearGate`).
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1h128` (`G1` `sr72_attn_gl`/`sr72_attn_gl2` for `HD=64` + `sr72_attn_gl2h`/`sr53_attn_gl128` for `HD=128` `1.2B`).

## 2. Hypothesis & Root-Cause Bottleneck Eliminated
- **Root Cause Verified via AOTAutograd (`min_cut_rematerialization_partition`)**:
  - Stock `_sliding_attn_pre` and `_full_attn_pre` launch 4 separate per-head reduction kernels in forward and 6–8 kernels in backward per layer (plus 4 more forward launches/layer replayed inside `inkling_ckpt._pre` on `1.2B` `act_ckpt=1`).
  - Crucially, in backward, `scaled_l2_clip` requires orthogonal reductions (`sum(dim=2)` per-head dot product AND `sum(dim=0)` cross-token scale gradient for `q_scale` `[H*HD]` and `rel_scale` `[H*DR]`). Inductor cannot fuse these orthogonal reductions, so it materializes full FP32 `[N, H, HD]` (`134–268 MB`) and FP32 `[N, H, DR]` (`33.6–67.1 MB`) intermediate tensors to HBM and reads them back in two extra split-reduction kernels — wasting **335–604 MB/layer** (`32.2 GB/step/GPU` across `n_micro=4` at `520M`, `43.5+ GB/step/GPU` at `1.2B`) plus `~1,000` kernel launches/step.
- **Exact-Math SM90 Design (`sr38_qk_clip_norm.py`)**:
  1. `fused_q_rel_clip`: fuses `q = scaled_l2_clip(q_raw, q_scale, qk_clip)` and `rel_states = scaled_l2_clip(rel_raw, rel_scale, rel_clip)` + optional full-attention `* log_scale[:, None, None]` (preserving exact intermediate BF16 `cvt.rn.bf16.f32` cast and exact IEEE `sqrt.rn.f32` / `div.rn.f32`). Forward writes zero auxiliary saved buffers; backward accumulates `[BM, BH, HD]` and `[BM, BH, DR]` in registers across persistent row tiles with `0` in-loop barriers into a compact L2-resident `[SPLIT_N, H*(HD+DR)]` (`<= 1.18 MB`) FP32 buffer reduced deterministically by `.sum(0)`.
  2. `fused_kv_clip_norm`: fuses `k = l2_clip(k_conv, qk_clip)` and `v = unweighted_rms_norm_f32(v_conv, eps).to(dt)` into 1 forward launch and 1 backward launch with zero auxiliary saved buffers.
  3. Automatically accelerates `1.2B` (`act_ckpt=1`) checkpoint recomputation because `inkling_ckpt._pre` invokes `M._SLIDE_PRE` and `M._FULL_PRE` directly.
  4. Offline SM90 `ptxas -v --gpu-name=sm_90a` verified across all 24 variants (`130M, 300M, 520M, 1.2B`): `0 B` spills everywhere, `128-bit ld.global.v4.b32 / st.global.v4.b32` transfers, `23–33` regs (`60–64 warps/SM`) on `kv` fwd/bwd & `q_rel` fwd, `80–90` regs (`20–24 warps/SM`, `0 B` SMEM at `HD=64`) on `q_rel` bwd.
  5. CPU & `TRITON_INTERPRET=1` unit tests (`tests/test_sr38_qk_clip_norm.py`) + `preflight.py` + `nanotb.score` pass across all 4 ladder shapes (`0` graph breaks, `saved=0.00 MB`, `grad_modes = 0.0`, `state_dict` keys unchanged).

## 3. Current Submission & Pre-Packed Next Step
- **Active Submission (`job 0`, 8-GPU Smoke, Rule 10)**:
  - Branch: `sr-38/kernel-a5-qkclip`
  - Tarball: `/workspace/sr38_a5_qkclip_smoke.tar.gz`
  - SHA-256: `58df4084bcd2bec07acb2cb4f5ad6ce93ff69e584306fc4f5dce5d185820d027` (`105 KB`, `budget.json`: `{"seconds": 1800, "smoke": true, "test_time_adaptation": false}`)
  - Expected Result: `ok == True`, `roundtrip_check == offsets_check == causal_check == stateless_check == True`, `dev_access == []`, clean `compile_s` and steady `130M` `step_ms < 199 ms`.
- **Pre-Packed Next Submission (Ready on Disk Before Smoke Completes, Rule 3)**:
  - Directory: `/workspace/a5_qkclip_bench` (mirrored in repo under `sr-38/kernel-a5-qkclip/bench/`)
  - Tarball: `/workspace/sr38_a5_qkclip_bench.tar.gz`
  - SHA-256: `5b1a44c920cb185db16a3a47918f38d242a3d16e00774cfe37e5e9aea00dcdcf` (`125 KB`, `preflight.py` PASS + simulated rank-0 raise verified in 8s per `2026-12-05 01:48 UTC` notice with zero collectives in `finally:`, `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}`)
  - Executes in one self-contained 8×H100 job:
    1. On-GPU SM90 FP32/BF16/`inference_mode` exactness gate + standalone compiled kernel microbenchmarks across all 4 ladder shapes (`130M, 300M, 520M, 1.2B`).
    2. In-run `130M` `seed=0` 200-step `STOCK` (`sr38=False`) vs `SR38` (`sr38=True`) loss-curve parity (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss_200| <= 0.01`) & post-20-warmup `max`-over-8-ranks `ms/step` median + 200-step checkpoint export & `rank_state_dict` / `M.load` resume verification.
    3. Full 8-rank NCCL DDP paired-batch interleaved `ABBA` (`STOCK -> SR38 -> SR38 -> STOCK`) `ms/step` (`max` over 8 ranks after 20 warmup steps) + 3-step `seed=0` parity across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B` `gd_g1h128`).
