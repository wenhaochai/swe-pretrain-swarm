# sr-72 `dq-v4`: exp_dq3 (job 25: dq pick a2 i1q1p0d1 1.65 ms vs a1 1.70, ABBA 1.0425/1.0313/1.0381x; WS dq rejected by its probe on the non-sliding case only: dq rel 8e-2 at sl=0, dr / dP exact) plus (a) `_bwd_dq_kernel_a2` DPV=1: the dP lag atomics as `atom.add.v4.f32` from a [1,4]-vector blocked layout (one convert_layout of the [BN, DR] row sums) instead of v2 in the mma layout, and n_slots 64/128/256 candidates for the dps scratch; (b) the WS probe now runs only the caller's sliding mode (the band dq is always sliding in this model), so `ws:*` reaches the v3 self-check and timing.

# sr-72 `dq-ws2`: exp_dq2 (job 24: a2 dq pick _dq_a2_i1q1p0d1 1.65 ms vs a1 1.69, ABBA 1.0418/1.0318/1.0376x) with the WS dq probe fixed for diagnosis: per (GPU, H, KV, DR, REL, window) child probe of the caller's shape, per-config WS_CFG_OK, stage lines, and the probe message in the candidate's exception text (the A/B harness clears _GL_REPORT, so job 24 lost the reason the probe failed). A2_DQ trimmed to the three that won or tied.

# sr-72 `dq-a2`: exp_a1all3 (all three A1 kernels, all-3-shape 200-step ABBA) plus six `_bwd_dq_kernel_a2` dq candidates (sr72_attn_dq64.py): the DSB dq with sr-08's fwd latency hiding, (IM, QOV, DPA, DQA) = interior tiles skip the mask, qk async under the bias read, dp async behind qk, dq async over the dr operand load. Same math and order. `A1_DQ` keeps only the job-22 pick `(0, 0, 64, 1)` as the baseline candidate. Plus `ws:*` candidates: `sr72_attn_dqws._ws_dq_kernel`, a warp-specialized dq (producer partition = K / V / PB cp.async ring with .noinc mbarriers, two consumer partitions = two heads of one KV group), even GQA only; its first launch per GPU runs in a child process with a timeout (`sr72_dqws_probe.py`), so a deadlock disables it instead of hanging the rank.

# sr-72 `a1-all3`: all three A1 head_dim-64 kernels on sr-45's all-3-shape 200-step ABBA harness

This is sr-45's `sr-45/a1-dkv64-all3-ab200` harness (`7d9dc3f78`). The A/B arms switch all three A1 kernels together (`train.py` `_set_a1`): sr-08 fwd `sr08_attn_fwd64`, sr-72 dq `sr72_attn_dq64` (`A1_DQ`, DSB), and sr-45 dkv `sr45_attn_dkv64`. The dispatch is `exp_a1f`'s `inkling_attn_fused.py` plus sr-45's `A1_DKV` / `GL_REPS`. The arms are still named `dkv64_0/1` in the logs; read them as a1 (all three kernels on) against g1 (gl2).

---

# `sr-45/a1-dkv64`: SM90 Hopper Gluon `op == "dkv"` Kernels & Shared A1 Harness (`head_dim = 64`)

Exact-math SM90 Hopper Gluon backward `dK + dV` (`op == "dkv"`, `sr45_attn_dkv64.py`) speedup over `v1_130m` + `G1` (`sr72_attn_gl2.py`) across all three `head_dim = 64` ladder shapes (`130M`, `300M`, `520M`), with zero changes to `op == "fwd"` (Part C, `sr-08`), `op == "dq"` (Part A, `sr-72`), or `head_dim == 128` (A2, `sr-53`).

## Components

- **`sr45_attn_dkv64.py`** (all 26 SM90 `ptxas -arch=sm_90a` candidate specializations verified `0 B` spill and 100% 8B-aligned SMEM stores):
  - `_dkv64_s3` & `_dkv64_s3p`: `BM=64, BN=64, LAGW=128, NW=4, maxnreg=248` (`228..236 regs, 111.0 KiB SMEM -> 2 CTAs/SM`), 3-stage `cp.async` ring buffer (2 barriers/tile), `GQA`-hoisted `pw_smem`, coalesced `[H, 2, N]` `[LSE, DELTA]` loads, 2-predicate `lim_n` mask, async `warpgroup_mma` overlap, and (`s3p`) cross-tile `PIPE=1` `dv/dk` WGMMA pipelining (`GQA=3` and `GQA=4`).
  - `_dkv64_bn128` & `_dkv64_bn128p`: `BM=64, BN=128, LAGW=256, NW=8, maxnreg=255` (`223..233 regs, 167.0 KiB SMEM`), dual-warpgroup `[8, 1]` shared-query `dkv` + collaborative `[4, 2]` `t = r @ P^T` + back-to-back `S^T`/`dP^T` WGMMAs + (`bn128p`) cross-tile `PIPE=1` `dv/dk` pipelining (`-47%` `Q/DO/R/LSE/DELTA` L2->SM traffic, `-25%` `r @ P^T` FLOPs, bit-identical output to `s3`, `GQA=3` and `GQA=4`).
  - `_dkv64_gqa4` & `_dkv64_bn128_gqa4`: head-grouped `BM_TOK=16 x GQA=4 -> RM=64` (`a = g * 16 + tok`) variants (`NW=4` `93.0 KiB SMEM -> 2 CTAs/SM` and `NW=8` `BN=128` `175.0 KiB SMEM`) with 8B-aligned `PaddedSharedLayout` skew (`[[LAGW, 2], [2 * LAGW, 4]]` / `[[LAGW, 1], [2 * LAGW, 4], [16 * LAGW, 16]]`) and 16-float coalesced `LDP` reads (`130M` and `520M`).
- **`a1_verify.py`**: pre-clock rank-0 smoke verification (Gate (a) FP32 reference unit tests across `130M`, `300M`, `520M` + unaligned `N=1999`, `torch.inference_mode()` safety, `GL_REPS=25` per-op `dkv` benchmarks, and end-to-end `InklingAttnFused` `fwd+bwd` timings).
- **`train.py`**: `--shape {130m,300m,520m,1.2b}`, async CUDA-event rank-max `ms/step` (median after 20 warmup steps), and `--ab_g1_ref 1 --step_cap 200` head-to-head `gd_g1` vs `gd_g1 + sr45_dkv64` 200-step timing & loss parity harness.
