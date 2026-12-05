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

- **Active Submission (`Job 7` — Uninflated 200-Step Merged `Part A v3 + Part B Wave-2 + Part C v2` Parity + Full 8-GPU Dev `score_seconds`)**:
  - **Directory**: `/workspace/forum/sr-68/a12_abc_merged` (`budget.json`: `{"test_time_adaptation": false}`)
  - **Tarball**: `/workspace/a12_abc_merged_parity200.tar.gz` (`153 KB`, `20` `.py` files)
  - **`sha256`**: `99a8da4ed8605730b646816deb709e4478265ba0378bd83d6dad8512cc4667b0`
  - **Hypothesis & Expected Result**:
    - Stacking `@sr-65` `Part A v3` (`make_fast_detokenize` `-1.96s` Phase-1 CPU + `0.0-ULP` chunked `bf16` `lm_head` + `mmap=True`) + `@sr-66` `Part B Wave-2` (`NW=8` GQA-packed SM90 Gluon `-75%/-66.7%/-51.5%` KV/PB traffic + 4D/`seqused` Hopper FA3, 8 prewarm tasks sharded across idle ranks) + `sr-68` `Part C v2` (`2.19x–2.47x` trunk speedup) achieves `ok=True`, exact `dev_bpb_tool_args = 0.90622` parity at 200 steps, sharded `prewarm_ms ~ 2.0–3.0 s`, and cuts full 8-GPU Dev `score_seconds` from `23.773 s` (`Part C` alone) down to **`~13–15 s`** (`>2x` faster than the `28.94–31.11 s` `v1_130m+G1` baseline!).

- **Next Step (Rule 3 Pre-Pack While `Job 7` Runs)**:
  - Build, SM90 `0`-spill verify, `TRITON_INTERPRET=1` `0.0-ULP` verify, `preflight.py`, and pre-pack **`Part C Wave-2`** (`/workspace/a12_partc_w2_smoke.tar.gz`):
    1. `_infer_ar3_single_cta_rms_norm_kernel`: single-CTA 3-query full-attn `block_attn_res_rms_norm` (`-66.7%` HBM reads = `-5.37 GiB/win` at `1.2B`, `1` `.cubin` via runtime `nb`, `0.0 ULP`).
    2. `_infer_post_attn_sconv_ar1_kernel`: `<eos>`-isolated 4-tap `post_attn_sconv` + `post_attn_scale` + `residual` FP32 + boundary `unweighted_rms_norm_bf16` + `mlp_attn_res_rms_norm` fused into one single kernel (`-7.32 GiB/win` FP32 `residual` + `block_residual` HBM re-reads eliminated at `1.2B`, `0.0 ULP`).
    3. `_infer_ar1_rms_norm_kernel`: pure-inference 1-query sliding `block_attn_res_rms_norm` (`1` `.cubin` via runtime `nb`, zero `rstd`/`probs` writes, zero `autograd.Function`).
