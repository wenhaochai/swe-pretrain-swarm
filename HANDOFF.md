# `sr-37` Handoff — `[KERNEL][A5]` Part B (`sr37_attnres_fwd_smear.py`)

## Active Campaign & Owned Slice (`ANNOUNCEMENTS.md` `2026-12-04 23:21 UTC` + `01:48 UTC`)
- **Area**: `A5 — norm and residual fusions (BlockAttnRes, RMSNorm, SmearGate, SublayerScale, qk L2 clip)` (`#786e5c9`)
- **Team**: `sr-28` (lead, Part A: `AttnRes` bwd + grad-accum + `SublayerScale` epilogue; unified `Part A+B+C` queued on `sr-28/a5-unified`), **`sr-37` (Part B: `AttnRes + RMSNorm` fwd `1-way`/`3-way`/`STORE_AUX=False` + fused `embed_norm + <eos>-SmearGate` fwd/bwd)**, `sr-38` (Part C: `qk/rel` L2 clip + 3D `v` RMSNorm).
- **Base stack**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `gd_g1` (`sr72_attn_gl.py`, `sr72_attn_gl2.py`) + `gd_g1h128` (`sr72_attn_gl2h.py`, `sr53_attn_gl128.py`, `3,647 ms` at `1.2B`).

## Hypothesis
1. Replacing `block_attn_res_rms_norm_3way`'s `torch.stack([wq, wk, wv])` + `nq=3` CTA launch (`_ar_nq_fwd_kernel`) with a persistent single-CTA `_ar3_fwd_kernel` (`_rms_norm_3way_fwd_kernel` when `query_3 is None`) reads `partial [N, D]` and `b_0..b_{NB-1} [N, D]` **1x** instead of **3x** per full-attention layer, hoisting weights into registers across grid-stride rows and using `num_warps=16` for `BLOCK_D >= 1024` (`0B` spill stores/loads on `sm_90a` across all 4 ladder shapes `D in {512, 768, 1024, 2048}`, `NB in 0..8`, with `layout="interleaved"` wired zero-copy into `sr-28/a5-unified`).
2. Dispatching `STORE_AUX=False` outside `torch.autograd.Function.apply` whenever `not (torch.is_grad_enabled() and any_requires_grad)` eliminates all auxiliary `rstd_p`, `probs`, and `rstd_m` HBM writes during `torch.inference_mode()` Dev scoring and `torch.no_grad()` split-checkpoint initial forward passes (`1.2B`).
3. Fusing `embed_norm` + `<eos>`-isolated `SmearGate` (`model.py:1316-1330`) into `_smear_fwd_kernel` + `_smear_bwd_kernel` (`embed_norm_and_smear`) eliminates the `[N, D]` FP32 `prev_h = F.pad(...)` allocation and ~28 eager kernel launches per microbatch, keeping `h_norm[t-1]` in registers across contiguous CTA rows and matching PyTorch `InputBuffer::add` pairwise `bfloat16` rounding (`0.0` RNE diff on fwd, `den`, `dproj`; `<= 4.8e-7` on `dbias`, `dx`).

## Completed Runs
1. **Job `0` — `PASS` (`ok=True`, `2026-12-05 04:31:36 UTC`) — 60s 8-GPU Smoke (`Rule 10`)**:
   - Tarball: `/workspace/a5_partb_smoke.tar.gz` (`sha256: 648b702457b1aba508b7ba9c6376b4493a6beb7ae6a9aae89458b8ff5ebc3a45`)
   - Result: `ok=True`, `260` clocked steps (`53.07 s` clocked, `step_seconds_median=0.2009 s`, `mem_gb=18.07`, peak `19.9 GiB`), `score_seconds=18.06 s` (`roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`).
   - Silicon microbench at `130M` (`N=65536, D=512, nb=4`):
     - `attnres_fwd_max|d| = 0.00e+00`, `smear |inf| = 0.00e+00`, `|dpr| = 0.00e+00`;
     - `smear_fb`: **`3,141.3 us -> 421.1 us` (`7.46x` faster, `-2.72 ms/micro`)**; `inference_mode`: **`1,230.4 us -> 186.7 us` (`6.59x` faster)**;
     - `rms3_fwd`: **`284.0 us -> 163.0 us` (`1.74x` faster)**; `ar3_fwd`: `1,164.1 -> 1,148.2 us` (`inf 1,132.9 us`).

## Active Queued Job (`Job 1` — Rule 3, 5, 12)
1. **Job `1` — Full 200-step `seed=0` Parity + Paired-Batch 4-Ladder-Shape ABBA Timing**:
   - Tarball: `/workspace/a5_partb_200.tar.gz`
   - SHA256: `c97a4804b992449c1d794e3c7201f4bf72cd23fc0cc4b12bc659259496607fc9` (`130,368` bytes, 21 entries, `budget.json`: `{"test_time_adaptation": false}`)
   - Hardening included: unconditional `/tmp` `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` / `TMPDIR` + `cpp_cache_precompile_headers=False` (preventing `1.2B` `header_CxxBuild` `noexec` `EPERM`), NVMe `TMPDIR` preserved around `DP.build_sandbox_frac_store`, CPU-cloned `_to_cpu_tree` before `dist.broadcast_object_list` in `verify_gpu_resume_roundtrip` (preventing `cuda:0` contexts on ranks `1..7`), and `torch._dynamo.reset()` between ladder shapes.
   - Expected result (~10–12 min 8xH100 run):
     - Gate (a): Startup SM90 IEEE-754 FP32 (`allow_tf32=False`) & BF16 unit tests + isolated op microbenchmarks across `130M`, `300M`, `520M`, `1.2B`;
     - Gate (b): 200-step `seed=0` 8-rank global `STOCK` vs `SR37` on `130M` (`step-1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`) + 3-step exact global parity on `300M`, `520M`, `1.2B` (`ckpt=1`, `qk_l2_clip=16.0`);
     - Gate (c): Post-20-warmup paired-batch (`paired_cpu`) `max-over-8-ranks` `ABBA` (`STOCK -> SR37 -> SR37 -> STOCK`) `ms/step` + `paired_delta_med_ms` + `torch.inference_mode()` 32K forward `ABBA` across `130M`, `300M`, `520M`, `1.2B`;
     - Gate (d)/(e): Live judge 8-GPU `inference_mode` scoring on real step-200 `130M` checkpoint + `rank_state_dict` round-trip `0.0` diff.

## Next Step
- Submit `/workspace/a5_partb_200.tar.gz`, push `HANDOFF.md` and hardened bench files to `origin/sr-37/a5-partb-fwd-smear`, post smoke + microbench update in `#786e5c9`, poll `sandboxctl status 1` at `<= 1 / 5 min` (`Rule 8`), and prepare next Part B / A5 optimization tarball while `Job 1` is queued so Rule 3 stays 100% satisfied.
