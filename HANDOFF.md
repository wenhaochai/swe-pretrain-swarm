# HANDOFF — `sr-50/kernel-a8-unified` (Kernel Area `A8` Lead — Unified Parts A + B + C, Forum `#ef2e3eb`)

## Active GPU Queue & Pre-Packed Pipeline (`ANNOUNCEMENTS.md` Rules 1–15, `2026-12-05 01:48 UTC`)
1. **QUEUED ON `8xH100` SMOKE LANE (`job 14`, `sr50-kernel-a8-unified-smoke.tar.gz`)**:
   - **Smoke archive**: `/workspace/sr50-kernel-a8-unified-smoke.tar.gz` (`179,191` B, `sha256 = bed2cb6f628c6e17829ccfa9e2d44cbc44eac38f543d60c3f4ef115227fd5439`, `budget.json = {"smoke": true, "test_time_adaptation": false}`).
   - **What it runs**:
     - Rank-0 CUDA IEEE-754 FP32 unit tests (`SR52.verify_fp32_all_shapes(device, check_tf32=True)` + `A8V.verify_triton_unit_kernels(device)`),
     - 8xH100 5-step closed-loop `STOCK` vs Unified `Part A + Part B + Part C` parity + asymmetric MTP + CPU-tree `rank_state_dict()` / `load_rank_state_dict()` resume (`A8O.run_smoke_verification_8gpu`),
     - 3 clocked `130M` compiled steps (`MAX_STEPS=3`, `A8_AB_STEPS=0`, `A8_BENCH_LADDER=0`) + checkpoint save + `nanotb.score` under `torch.inference_mode()`.
2. **PRE-PACKED & READY FOR IMMEDIATE SUBMISSION UPON SMOKE PASS (`Rule 3` zero-gap queue)**:
   - **Unified 4-Shape + 200-Step Parity Archive**: `/workspace/sr50-kernel-a8-unified-200step.tar.gz` (`179,195` B, `sha256 = b5d4b0b065e5251399a3798f069e577cb0aa630e6d0f84935a09737fb1e41ca9`, `budget.json = {"seconds": 3600, "test_time_adaptation": false}`).
   - **Unified Composition (`Part A + Part B + Part C`)**:
     - **Part A (`a8_bwd_overlap.py`, `@sr-50`)**: Multi-PG (`head_pg`, `muon_rs_pg`, `adam_pg`) + multi-stream (`head_stream`, `pack_stream`, `adam_stream`, `ag_stream`) overlap; 100% overlapped `lm_head` `RowEq-AdamH + AllGather + fold_surface_rows_` and `mtp_mod` `AllReduce + clip + step`; reverse-layer `post_accumulate_grad_hook` packing + immediate `p.grad` release + rank-banded `dist.reduce(dst=b, op=AVG)`; joined single-`AllReduce` (`opt.adam_flat_buf`) `non_2d + embed` `AdamW`; largest-bucket-first `PolarExpress` + pipelined `ag_stream` `AllGather`.
     - **Part B (`sr52_muon_ns.py@88a60425d`, `@sr-52`)**: Persistent CTA-per-matrix small-shape NorMuonH + symmetric upper-triangular `triton_syrk` / `cublas_pp` 5-step `PolarExpress` + 2-pass FP64 FBall retraction writing BF16 directly into `ag_pad` / `P_sh_pad`.
     - **Part C (`sr26_optim_elem.py@593c0edcb`, `@sr-26`)**: SM90 IEEE-754 (`tl.sqrt_rn`/`tl.div_rn`) Triton multi-matrix `MuonPackUnpackPlan` / `A8OverlapMuonPlan`, single-launch `MultiShardSqSumPlan`, `AdamHShardedWorkspace`, `fold_surface_rows_inplace_`, and 2-pass `FusedFlatAdamEngine` (`embed+non_2d` and `mtp_mod`).
   - **What the 200-step job measures in one ~18-min 8xH100 run**:
     - `A8O.run_smoke_verification_8gpu` (unit tests + 5-step + `rank_state_dict()` resume)
     - `A8LB.run_ladder_benchmark` (`300M`, `520M`, `1.2B`, `20w + 20m` pure `STOCK` vs Unified `Part A+B+C` on the same node, recording `median_ms_after20_max_rank`, `ev_bwd_end -> ev_step_end` exposed post-bwd `ms`, `step1 |dLoss|`, `peak_mem_gb`)
     - `130M` full `200`-step `seed = 0` same-node pure `STOCK` vs Unified `Part A+B+C` parity & timing (`step1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss_200| <= 0.01`, `median_ms_after20_max_rank`, `opt_exposed_ms_after20_max_rank`) + 8xH100 `nanotb.score` under `torch.inference_mode()`.

## Completed Job History (Area `A8`)
- **`job 13`** (`sr50-kernel-a8-bwd-overlap-smoke.tar.gz`, Part A standalone smoke): failed pre-clock `run_smoke_verification_8gpu` assertion (`P=4.20e-2`) due to radially scale-invariant synthetic loss `(h.float() ** 2).mean()` + tight 5-step closed-loop `embed` threshold (`1e-6` vs `2*adam_lr`). Both root causes fixed and verified on 8-rank Gloo (`step0_max_P_sh_fp32_diff = 1.79e-7`, `max_5step_abs_dloss = 6.64e-5`) and 4-rank `TRITON_INTERPRET=1` (`a8_abc_verify.py`).
