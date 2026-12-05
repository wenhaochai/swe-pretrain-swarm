# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `01:48 UTC`)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A: `AttnRes` bwd + grad-accum + `SublayerScale` epilogue + `inkling_ckpt` `_IAR2`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`).

## Hypothesis
1. Replacing `block_attn_res_rms_norm_3way`'s `torch.stack([wq, wk, wv])` + `nq=3` CTA launch (`_ar_nq_fwd_kernel`) with a persistent single-CTA `_ar3_fwd_kernel` (`_rms_norm_3way_fwd_kernel` when `query_3 is None`) reads `partial [N, D]` and `b_0..b_{NB-1} [N, D]` **1x** instead of **3x** per full-attention layer (`3x` HBM read reduction), while hoisting weights into registers across grid-stride rows and using `num_warps=16` for `BLOCK_D >= 1024` (`0B` spill stores/loads on `sm_90a` across all 4 ladder shapes `D in {512, 768, 1024, 2048}`, `NB in 0..8`).
2. Dispatching `STORE_AUX=False` outside `torch.autograd.Function.apply` whenever `not (torch.is_grad_enabled() and any_requires_grad)` eliminates all auxiliary `rstd_p`, `probs`, and `rstd_m` HBM writes during `torch.inference_mode()` Dev scoring and no-grad forward passes.
3. Fusing `embed_norm` + `<eos>`-isolated `SmearGate` (`model.py:1316-1330`) into `_smear_fwd_kernel` + `_smear_bwd_kernel` (`embed_norm_and_smear`) eliminates the `[N, D]` FP32 `prev_h = F.pad(...)` allocation and ~28 eager kernel launches per microbatch, keeping `h_norm[t-1]` in registers across contiguous CTA rows and matching PyTorch `InputBuffer::add` pairwise `bfloat16` rounding (`0.0` RNE diff on fwd, `den`, `dproj`; `<= 4.8e-7` on `dbias`, `dx`).

## Pre-Submission Verification Completed
- `ptxas -v -arch=sm_90a`: `0B` spill stores / `0B` spill loads across all 30+ `(kernel, D, NB)` specializations on `130M`, `300M`, `520M`, `1.2B`.
- `TRITON_INTERPRET=1 python3 /workspace/tests/test_sr37_partb.py`: `4/4 PASS` (FP32 & BF16 fwd/bwd + `torch.inference_mode()` + `<eos>` tile boundaries + `LAYOUT_INTERLEAVED` & `stacked` + end-to-end `Inkling2Mini`).
- `preflight.py /workspace/a5_partb_smoke`: `10/10 PASS` (`causal max diff 0.0`, `stateless max diff 0.0`, `grad_modes max diff 0.0`).
- DDP safety (`01:48 UTC` note): rank-0 `gpu_self_check_and_bench` wrapped in `try/except` with `traceback.print_exc()` before `dist.barrier()`, and collectives gated off in `finally:` on abnormal exit.

## Job Queue Status
- **Job 0 (Smoke — submitting now)**:
  - Tarball: `/workspace/a5_partb_smoke.tar.gz`
  - SHA256: `648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45` (`117,732` bytes, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`)
  - Expected result: `ok=True` after 60 clocked seconds on 8xH100 + `load()` / `inference_mode` scorer checks (`roundtrip/offsets/causal/stateless=True`), plus `[sr37_check]` silicon `0.0` exactness and `[sr37_bench]` H100 op timings in `train.log`.
- **Next Step (Job 1 — building & pre-packing immediately while Job 0 is queued, Rule 3)**:
  - Build `/workspace/a5_partb_200` (`budget.json`: `{"test_time_adaptation": false}`): 200-step `seed=0` in-run `stock (gd_g1)` vs `sr37` parity & median `ms/step` (`steps 21..200`, max over ranks) + 8-GPU 4-shape ladder benchmark (`130M`, `300M`, `520M`, `1.2B` `ckpt=split`, both training fwd+bwd and `torch.inference_mode()` fwd) + standalone 4-shape H100 op microbenchmark; run `preflight.py`, pack `/workspace/a5_partb_200.tar.gz`, and queue immediately when Job 0 completes.
