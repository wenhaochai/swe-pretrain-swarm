# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`) + **All-4-Ladder-Shape Rule 12 Verification**:
    - Calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100 including post-step-1 `mtp_opt` AdamW moment allocation + Phase-2 `A6` `SAVES_ACT` / `mlp_core_sac_mm` HBM guard + `A11` zero-copy `v2` `+10.63 GiB` / `v1` `+12.50 GiB` `GraphedTrunkEngine` pool budget, leaving `130M`, `300M`, `520M` 100% untouched),
    - Priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`) across `"sac_mm_ns"`/`"sac_full"` -> `"sac_mm"` -> `"sac_post"` -> `"mlp_only"` -> `"split"`,
    - Window-exact `micro=2` (`N=65,536, n_micro=2`) vs `micro=1` (`N=32,768, n_micro=4`) frontier,
    - One-line `sr59_ckpt_policy.install(M, inkling_ckpt)` clean ladder drop-in (`sr-59/a10_prod/`, `0` diff to `model.py`) with Phase-2 `A4`/`A5`/`A6`/`A9`/`A11` bridges and `torch._dynamo.config.cache_size_limit >= 128` (`accumulated >= 1024`),
    - Zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).

- **Completed Live 8xH100 Results**:
  - **`Job 8` (`nanotb/747`, `sr59_a10_12b_parity200.tar.gz`, SHA-256 `6288b9002927bb1b3ebf2d86520ff5d3e8d7de273f5817bb6298f2e8170e0211`) — `ok=True`! Full 4-Arm `BAAB` x 200-Step `1.2B` Parity, `micro=1 vs micro=2` Frontier, & Dev Score PASSED (`1.2581x` Faster at `1.2B`)**:
    - **Headline (Rule 12)**: **`A10 unified Part A+B+C (m1_sac12_post6, micro=1): 1.26 times faster at 1.2B`** (`3,672.83 ms/step -> 2,919.26 ms/step`, **`-753.56 ms/step` = `1.2581x`**, clocked `cand_1 = 2,909.11 ms/step`, `67.18 GiB` peak / `67.46 GiB` reserved vs `33.70 GiB` baseline).
    - **Judge verification**: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `score_seconds = 68.30 s`, **200-step (`209.7M` tok, `584.61 s` clock) `dev_bpb = 0.344613`**.
    - **4-Arm Drift-Cancelled `BAAB` x 200-Step `seed=0` Parity**: Step-1 `|dLoss|` = `3.58e-6`; all 4 `cand_vs_base` pairs have `final_abs` in `[0.002022, 0.007373] <= self_final_hi (0.009395)` (`parity_ok = True`); `seg_resume_ok = True` (`1.23e-5`, `0` key diff).
  - **`Job 9` (`nanotb/758`, `sr59_a10_12b_parity200_v8.tar.gz`, SHA-256 `4f94c7be1e44a315d0a32d74d98fda8635d134788ecf8f40ba44c950edf1db1b`) — `ok=True`! `18/18` Wave-2 `sac_mm` (`_ckpt_sconv_and_scale`) Diagnostics**:
    - **Speed & HBM**: **`1.2332x` faster at `1.2B`** (`3,676.98 -> 2,981.72 ms/step`, `-695.25 ms/step`), **`64.51 GiB` peak / `64.92 GiB` reserved**, `seg_resume_ok = True` (`1.72e-5`), `dev_bpb = 0.348443`.
  - **`Job 10` (`sr59_a10_all4_ladder_v9.tar.gz`) & `Job 11` (`sr59_a10_all4_smoke_v10.tar.gz`, `25.56 s` wall) — Clean `<1 s` Collective-Safe Unit-Suite Exits**:
    - `Job 11` caught `model.py`'s `.is_cuda -> torch.bfloat16` hardcoded branches (`Block.forward:1143`, `_mlp_and_sconv:934`, `_attn_call:783`, `dynamic_sconv:628`) inside `a10_unit_suite.py:_run_fp32_stack_check` in `25.56 s` with zero hang across all 8 ranks. Fixed in `v11` (`_IAR2=None`, `_HAS_TRITON=False`, pure-FP32 `dynamic_sconv`/`static_sconv`/`_MLP_POST`/`_MLP_POST_NORMED` inside `try/finally`, `GQA=4` `heads=8, kv_heads=2` on both `hd=64` & `hd=128`, plus `_iaf._GL_STATE` reset and `cache_size_limit >= 128`).

- **Active GPU Smoke (`Job 12`, Rule 10) & Pre-Packed `v11` Tarballs on Deck (`Rules 3, 4, 5, 10, 12, 14`)**:
  - **Active GPU Smoke (`Job 12`, Rule 10)**: `/workspace/sr59_a10_all4_smoke_v11.tar.gz` (`155,033 B`, SHA-256 `da6a703cd766f0415d4607f8b273aba2dd2fb0fae1559b69220f22f5165c1b4d`):
    - Wave-3.2 zero-`_torch_ckpt`, zero-nested-autograd `sr43_sac_ckpt.py` (`_SacSconvScaleFn`, `_SacSconvScaleAddFn`, `_SacMlpTailFn`, `_ISC.static_sconv_bwd_op`, `"sac_full"` / `"sac_mm_ns"` saving BF16 `sc_out` at `+256 MiB/layer`, `_fire_a9_pre_mlp_cb` across all SAC modes + `A6_MODE >= 2`),
    - Verified pure-FP32 CUDA isolation (`0.0` ULP on `hd=64` & `hd=128` `GQA=4`) + compiled BF16 `N=2048` trunk + `_GL_STATE` cleanup + `1.2B` frontier smoke check + `20` clocked steps.
  - **Pre-Packed All-4-Ladder-Shape 200-Step `BAAB` Parity Run (On Deck for `Job 13` `0 s`-Gap Launch)**: `/workspace/sr59_a10_all4_ladder_v11.tar.gz` (`155,058 B`, SHA-256 `692697a9ad24b58ef826b8bc1b0c481e0e43012394b0140b66f04562db2e6bf7`):
    - Full 4-arm `BAAB` across `130M`, `300M`, `520M` (`15` warmup + `20` timed steps/arm, full `_GL_STATE`/Dynamo/Inductor reset between shapes) + `1.2B` 8-row frontier + 4-arm `BAAB` x 200-step `seed=0` parity + step-20 segment resume + `dev` score.
  - **Pre-Packed Merge-Ready Clean Ladder Drop-In (`sr-59/a10_prod/`)**: `/workspace/sr59_a10_prod_v11.tar.gz` (`136,033 B`, SHA-256 `6606a7118211668e7760957fe524fc3885365ecf5277e399b99d09330b967165`):
    - Zero benchmark overhead (`0` diff to `model.py`), end-to-end verified across `A4` (`G2_BWD2=3`), `A5` (`0.0` ULP `TRITON_INTERPRET=1`), `A6` (`mlp_core_sac_mm` + `+1.17 GiB` slab -> `8x sac_mm_ns + 10x sac_mm = 67.93 GiB <= 68.0 GiB`), `A9` (`_fire_a9_pre_mlp_cb` + `_sr27_ag_cb`), and `A11` (`sac_full_attn_pre/post` + `install_a11_sr63_bridge` + `v2` zero-copy `10.63 GiB` -> `18x sac_post = 67.57 GiB <= 68.0 GiB`).
  - **Branches**: `origin/sr-59/a10-12b-ckpt-policy`, `origin/sr-59/a10_all4_smoke_v11`, `origin/sr-59/a10_all4_ladder_v11`, `origin/sr-59/a10_prod`
