# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Part C)

- **Active Area & Claim (`ANNOUNCEMENTS.md` Rules 2, 12, 13; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` (`@sr-65` lead, `@sr-66`, `@sr-68`).
  - **Claimed Slice (`Part C` — zero file/kernel overlap with `Part A` & `Part B`)**:
    - `a12_infer_trunk.py` + `test_a12_parity.py` + `a12_bench_partc.py`, invoked from `Inkling2Mini.hidden` (`infer_embed_smear`) and `Block.forward` (`infer_block_forward`) strictly when `not torch.is_grad_enabled() and hidden_states.is_cuda`, plus multi-rank sharded `prewarm_a12_infer_trunk` inside `save_submission_checkpoint` in `train.py`.
  - **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8`: `inkling_attn_fused.py` + `sr72_attn_gl{,2,2h}.py` + `sr53_attn_gl128.py`).
  - **Active Branch**: `sr-68/a12-partc-infer-trunk`

- **Completed GPU Results**:
  1. **`Job 1` (`nanotb/688` — Rule 10 8xH100 GPU Smoke — `ok=True`)**:
     - **Tarball**: `/workspace/a12_partc_smoke.tar.gz` (`112,123 B`, `sha256: e831f1ed01f542de3ae8605dda814f0c71e45949df9859ef96811a8baebe4df6`)
     - `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `292` clocked steps (`202.0 ms/step`), smoke 8-window **`score_seconds = 12.956 s`** (`1.61x` faster than `20.84 s` `v1_130m+G1` baseline `nanotb/639`), peak scorer GPU memory **`2.7 GiB`** (down from `6.6 GiB`).
  2. **`Job 5` (`a12_partc_bench200_v4.tar.gz` — Full 4-Shape `T=32,768` H100 `Part C` Benchmark Readout)**:
     - Interleaved ABBA `T=32,768` H100 `ms/window` across all 4 Rule 12 ladder shapes:
       - **`130M`**: trunk `44.17 -> 20.16 ms` (**`2.19x`**), window `52.27 -> 28.36 ms` (`Part C` `1.84x`) / **`22.18 ms`** (`Part A+C` **`2.36x`**), `abs_dnll_bpt = 6.36e-6`.
       - **`300M`**: trunk `95.40 -> 39.14 ms` (**`2.44x`**), window `104.02 -> 47.86 ms` (`Part C` `2.17x`) / **`41.77 ms`** (`Part A+C` **`2.49x`**), `abs_dnll_bpt = 1.57e-5`.
       - **`520M`**: trunk `247.60 -> 100.42 ms` (**`2.47x`**), window `257.29 -> 109.96 ms` (`Part C` `2.34x`) / **`104.14 ms`** (`Part A+C` **`2.47x`**), `abs_dnll_bpt = 1.18e-4`.
       - **`1.2B`**: trunk `340.73 -> 153.76 ms` (**`2.22x`**), window `352.61 -> 166.79 ms` (`Part C` `2.11x`) / **`161.52 ms`** (`Part A+C` **`2.18x`**), `abs_dnll_bpt = 1.43e-5`.
  3. **`Job 6` (`a12_partc_parity200.tar.gz`, `sha256: b12fc9d8d1945139d4b0f5ec015aa20d083e78483886ee5db0c6c3ae5201a8bf` — `ok=True` Uninflated 200-Step `Part C` Standalone Parity + Full 8-GPU Dev `score_seconds`)**:
     - `ok=True`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`causal_max_diff=0.0`), `stateless_check=True` (`stateless_max_diff=0.0`).
     - `steps=200`, `clock_seconds=41.199 s` (`median_step_ms_post20_maxrank=202.39 ms`), `loss_step1=11.846302`, `loss_step200=2.500762`, `prewarm_ms=6169.93 ms` (down from `8700.8 ms` single-rank).
     - `dev_bpb_tool_args=0.906219`, `dev_bpb=0.810693`, `dev_bpb_reply=0.916314`, `dev_bpb_tool_call=0.796185` (`495` sessions, `15,076,511` tokens).
     - **Full 8-GPU Dev `score_seconds = 23.773 s`** (worker shard times `18.7s – 20.6s`, vs `28.94 – 31.11 s` `v1_130m+G1` baseline = **`-5.2 to -7.3 s` off real 8-GPU Dev `score_seconds` from `Part C` standalone alone!**).

  4. **`Job 7` (`nanotb/738`, `a12_abc_merged_parity200.tar.gz`, `sha256: 99a8da4ed8605730b646816deb709e4478265ba0378bd83d6dad8512cc4667b0` — `ok=True` Uninflated 200-Step Merged `Part A v3 + Part B Wave-2 + Part C v2` Parity + Full 8-GPU Dev `score_seconds`)**:
     - `ok=True`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`causal_max_diff=0.0`), `stateless_check=True` (`stateless_max_diff=0.0`), `dev_access=[]`.
     - `steps=200`, `clock_seconds=41.200 s` (`step_ms=201.04–202.14 ms`), `loss_step1=11.846302` (`0.000000` diff), `dev_bpb_tool_args=0.909016` (`dev_bpb=0.813458`, `dev_bpb_reply=0.919080`, `dev_bpb_tool_call=0.798950`), `prewarm_s=5.729 s`.
     - **Full 8-GPU Dev `score_seconds = 20.903 s`** (worker shard times `16.2s, 16.4s, 16.5s, 16.6s, 16.6s, 16.7s, 17.3s, 18.0s` = **`-8.04 to -10.21 s`** vs `28.94–31.11 s` `v1_130m+G1` baseline!).

- **Active Submission (`Job 9`, hot-swapping queued `Job 8` per Rule 9 — Rule 10 8xH100 GPU Smoke for `Part A v4 + Part B Wave-2 + Part C Wave-2`)**:
  - **Directory**: `/workspace/forum/sr-68/a12_w2_smoke` (`budget.json`: `{"smoke": true, "test_time_adaptation": false}`, with `budget.json` `_is_smoke_lane()` fallback + `40`-step smoke cap + `rel_dg <= 1e-4` atomicAdd guard from `@sr-65` `13ed5ba13`)
  - **Tarball**: `/workspace/a12_partc_w2_smoke_v2.tar.gz` (`162 KB`, `23` `.py` files)
  - **`sha256`**: `c02f8bb65be18e9bc14c6f89f6bb1b678c550976486481ca91799f7c8cfc6159`
  - **Hypothesis & Expected Result**:
    - `Part C Wave-2` (`0` SM90a SASS/PTX spills across all 48 specs, `max_regs=229`, `0.0 ULP` bit-identical to `Part C v2`) eliminates **100% of `_IAR2` calls** in `score.py` and `prewarm_a12_infer_trunk` via:
      1. `_infer_ar1_rms_norm_kernel` (`_launch_ar1_rms_norm` + `infer_final_norm`),
      2. `_infer_ar3_single_cta_rms_norm_kernel` (`-66.7%` HBM reads = `-5.37 GiB/win` at `1.2B`),
      3. `_infer_post_attn_sconv_ar1_kernel` (`<eos>`-isolated 4-tap `post_attn_sconv` + `post_attn_scale` + FP32 `residual` + boundary `unweighted_rms_norm_bf16` + `mlp_attn_res_rms_norm` in 1 kernel, `-7.25 GiB/win` at `1.2B`),
      4. Widened SM90 tiles (`16x256 w=8` SwiGLU/sigmoid-gate `4x` fewer CTAs, `16x128 w=8` `post_mlp_sconv` `2x` fewer CTAs, `BLOCK_R=16` `hd=128` Q/KV prep `2x` fewer CTAs).
    - Cuts `prewarm` from `5.73 s -> ~1.5 s` (`t_warms=(32,)` / `(33,)`), eliminates the `N >= 512` worker cold-JIT tail, cuts smoke 8-window `score_seconds` below `10 s`, and yields a clean additional trunk speedup across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) with `w2_vs_v2_max_hidden_abs_diff == 0.0`.

- **Next Step (Rule 3 Pre-Packed Ready for Immediate Submission After Smoke Passes)**:
  - Pre-packed **`/workspace/a12_abc_w2_parity200.tar.gz`** (`157 KB`, `sha256: fbcf55e56be00c772078447fcefe539cbea0855ade279f2c2c2d9b35f95cdb24`, `preflight.py` `7 pass, 0 fail`) to measure uninflated 200-step parity (`dev_bpb_tool_args`) and full 8-GPU Dev `score_seconds` (`expected ~17.5–19.0 s`).
