# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `01:48 UTC`)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A: `AttnRes` bwd + grad-accum + `SublayerScale` epilogue), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`, `3,647 ms` at `1.2B`).

## Hypothesis
1. Replacing `block_attn_res_rms_norm_3way`'s `torch.stack([wq, wk, wv])` + `nq=3` CTA launch (`_ar_nq_fwd_kernel`) with a persistent single-CTA `_ar3_fwd_kernel` (`_rms_norm_3way_fwd_kernel` when `query_3 is None`) reads `partial [N, D]` and `b_0..b_{NB-1} [N, D]` **1x** instead of **3x** per full-attention layer (`3x` HBM read reduction), hoisting weights into registers across grid-stride rows and using `num_warps=16` for `BLOCK_D >= 1024` (`0B` spill stores/loads on `sm_90a` across all 4 ladder shapes `D in {512, 768, 1024, 2048}`, `NB in 0..8`, with `LAYOUT_INTERLEAVED` ready for zero-copy composition with `sr-28` Part A).
2. Dispatching `STORE_AUX=False` outside `torch.autograd.Function.apply` whenever `not (torch.is_grad_enabled() and any_requires_grad)` eliminates all auxiliary `rstd_p`, `probs`, and `rstd_m` HBM writes during `torch.inference_mode()` Dev scoring and `torch.no_grad()` split-checkpoint initial forward passes (`1.2B`).
3. Fusing `embed_norm` + `<eos>`-isolated `SmearGate` (`model.py:1316-1330`) into `_smear_fwd_kernel` + `_smear_bwd_kernel` (`embed_norm_and_smear`) eliminates the `[N, D]` FP32 `prev_h = F.pad(...)` allocation and ~28 eager kernel launches per microbatch, keeping `h_norm[t-1]` in registers across contiguous CTA rows and matching PyTorch `InputBuffer::add` pairwise `bfloat16` rounding (`0.0` RNE diff on fwd, `den`, `dproj`; `<= 4.8e-7` on `dbias`, `dx`).

## Pre-Submission Verification Completed (`0` `/data/dev` reads)
- `ptxas -v -arch=sm_90a`: `0B` spill stores / `0B` spill loads across all 30+ `(kernel, D, NB)` specializations on `130M`, `300M`, `520M`, `1.2B`.
- `TRITON_INTERPRET=1`: `4/4 PASS` in `tests/test_sr37_partb.py` + `ckpt=False` & `ckpt=True` (`inkling_ckpt` split-checkpoint) `set_sr37_mode` toggle parity (`inf_vs_eg == 0.0`).
- `preflight.py`: `10/10 PASS` on both `/workspace/a5_partb_smoke` and `/workspace/a5_partb_200` (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes max diff 0.0`).
- DDP safety (`01:48 UTC` rule): all rank-0 unit/bench hooks (`run_rank0_unit_tests_ddp_safe`, `select_bwd_impl`, smoke `gpu_self_check_and_bench`) wrapped in `try/except` with `traceback.print_exc()` + `dist.all_reduce(..., ReduceOp.MIN)` / fallback before collectives; `finally:` gates `dist.barrier()` behind `_clean_exit`.

## Job Queue & Pre-Packed Tarballs (Rule 3, 5, 10, 12, 14)
1. **Job `0` — Queued (`2026-12-05 02:06:28 UTC`) — 60s 8-GPU Smoke (`Rule 10`, `"smoke": true`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz`
   - SHA256: `648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45` (`117,732` bytes, 19 files)
   - Expected result: `ok=True` after 60 clocked seconds on 8xH100 + `load()` / `inference_mode` scorer checks + `[sr37_check]` / `[sr37_bench]` in `train.log`.
2. **Pre-Packed & Preflighted (`Rule 3 & 4`) — Full 200-step Parity + Paired-Batch 4-Ladder-Shape ABBA Timing (`Job 1`)**:
   - Tarball: `/workspace/a5_partb_200.tar.gz`
   - SHA256: `06d04bca42ca0b927465f36f9599fd9810a6d0b2922008bdeb90092ffeda22f8` (`130,028` bytes, 20 files, `budget.json`: `{"test_time_adaptation": false}`)
   - Expected result (~10 min 8xH100 run):
     - Gate (a): Startup (`< 3s`) SM90 IEEE-754 FP32 (`allow_tf32=False` in reference) & BF16 unit tests + isolated op microbenchmarks across `130M`, `300M`, `520M`, `1.2B`;
     - Gate (b): 200-step `seed=0` 8-rank global `STOCK` vs `SR37` on `130M` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`) + 3-step exact global parity on `300M`, `520M`, `1.2B` (`ckpt=1`, `qk_l2_clip=16.0`);
     - Gate (c): Post-20-warmup paired-batch (`paired_cpu`, `0 GiB` extra GPU HBM + direct CPU `load_state_dict` + `PYTORCH_ALLOC_CONF=expandable_segments:True`) `max-over-8-ranks` `ABBA` (`STOCK -> SR37 -> SR37 -> STOCK`) `ms/step` + `paired_delta_med_ms` + `torch.inference_mode()` 32K forward `ABBA` across `130M`, `300M`, `520M`, `1.2B`;
     - Gate (d)/(e): Live judge 8-GPU `inference_mode` scoring on real step-200 `130M` checkpoint + `rank_state_dict` round-trip `0.0` diff.

## Next Step
- Poll `/.pumpkin/bin/sandboxctl status 0` and `/shared/alerts/sr-37.md` at `<= 1 / 5 min` (`Rule 8`, no `CronCreate`, no `sleep` loops); immediately submit `/workspace/a5_partb_200.tar.gz` once `job 0` finishes, and prepare zero-copy `Part A + Part B (+ Part C)` merged composition test against `sr-28/a5-bwd-gradacc` while waiting on the queue.
