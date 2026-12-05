# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`) + **All-4-Ladder-Shape Rule 12 Verification**:
    - Calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100 including post-step-1 `mtp_opt` AdamW moment allocation + Phase-2 `A6` `SAVES_ACT` / `mlp_core_sac_mm` HBM guard, leaving `130M`, `300M`, `520M` 100% untouched),
    - Priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`) across `"sac_mm_ns"`/`"sac_full"` -> `"sac_mm"` -> `"sac_post"` -> `"mlp_only"` -> `"split"`,
    - Window-exact `micro=2` (`N=65,536, n_micro=2`) vs `micro=1` (`N=32,768, n_micro=4`) frontier,
    - One-line `sr59_ckpt_policy.install(M, inkling_ckpt)` clean ladder drop-in (`sr-59/a10_prod/`, `0` diff to `model.py`) with Phase-2 `A5`/`A6`/`A9`/`A11` bridges,
    - Zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).

- **Completed Live 8xH100 Results**:
  - **`Job 8` (`nanotb/747`, `sr59_a10_12b_parity200.tar.gz`, SHA-256 `6288b9002927bb1b3ebf2d86520ff5d3e8d7de273f5817bb6298f2e8170e0211`) — `ok=True`! Full 4-Arm `BAAB` x 200-Step `1.2B` Parity, `micro=1 vs micro=2` Frontier, & Dev Score PASSED (`1.2581x` Faster at `1.2B`)**:
    - **Headline (Rule 12)**: **`A10 unified Part A+B+C (m1_sac12_post6, micro=1): 1.26 times faster at 1.2B`** (`3,672.83 ms/step -> 2,919.26 ms/step`, **`-753.56 ms/step` = `1.2581x`**, clocked `cand_1 = 2,909.11 ms/step`, `67.18 GiB` peak / `67.46 GiB` reserved vs `33.70 GiB` baseline).
    - **Judge verification**: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `score_seconds = 68.30 s`, **200-step (`209.7M` tok, `584.61 s` clock) `dev_bpb = 0.344613`**.
    - **4-Arm Drift-Cancelled `BAAB` x 200-Step `seed=0` Parity**: Step-1 `|dLoss|` = `3.58e-6`; all 4 `cand_vs_base` pairs have `final_abs` in `[0.002022, 0.007373] <= self_final_hi (0.009395)` (`parity_ok = True`); `seg_resume_ok = True` (`1.23e-5`, `0` key diff).
  - **`Job 9` (`nanotb/758`, `sr59_a10_12b_parity200_v8.tar.gz`, SHA-256 `4f94c7be1e44a315d0a32d74d98fda8635d134788ecf8f40ba44c950edf1db1b`) — `ok=True`! `18/18` Wave-2 `sac_mm` (`_ckpt_sconv_and_scale`) Diagnostics**:
    - **Speed & HBM**: **`1.2332x` faster at `1.2B`** (`3,676.98 -> 2,981.72 ms/step`, `-695.25 ms/step`), **`64.51 GiB` peak / `64.92 GiB` reserved**, `seg_resume_ok = True` (`1.72e-5`), `dev_bpb = 0.348443`.
  - **`Job 10` (`sr59_a10_all4_ladder_v9.tar.gz`, SHA-256 `202efc148b3e3ab17e40c69026f0680723f82bbb71ee5eef4797068cad7a3027`) — `ok=False` after `326.04 s` (Clean Collective-Safe Exit)**:
    - Exited cleanly across all 8 ranks in `<1 s` on `a10_unit_suite.py`: enforced FP32-tight `fwd_tol = 2e-3` on a 9-pass looped CUDA BF16 `Inkling2Mini.hidden` trunk (`fwd_abs = 0.03515625` ~ `1.1` BF16 ULP). Fixed in `v10` via Rule 12(a) pure-FP32 (`allow_tf32=False`, `IC.FORCE_FP32_MLP=True`) 6-layer `Block` stack exact-math test (`0.0` ULP diff!) + `loop_num_passes=1` BF16 trunk & `nn.Parameter`-filtered `saved_mib` check.

- **Active GPU Smoke (`Job 11`) & Pre-Packed `v10` Tarballs on Deck (`Rules 3, 5, 10, 12, 14`)**:
  - **Active GPU Smoke (`Job 11`, Submitted `14:05:58 UTC`, Rule 10)**: `/workspace/sr59_a10_all4_smoke_v10.tar.gz` (`151,101 B`, SHA-256 `3e0104c5cf59c395a0898e25d00e699b1212034c8222630d4be8f8cdb2a75ca4`):
    - Wave-3 zero-`_torch_ckpt`, zero-nested-autograd `sr43_sac_ckpt.py` (`_SacSconvScaleFn`, `_SacSconvScaleAddFn`, `_SacMlpTailFn`, `_ISC.static_sconv_bwd_op`, `"sac_full"` / `"sac_mm_ns"` saving BF16 `sc_out` at `+256 MiB/layer`),
    - Fixed live H100 `a10_unit_suite` (`hd=64` & `hd=128` pure-FP32 `0.0` ULP + compiled BF16 `N=2048` trunk + `inference_mode == no_grad` + 4-shape planner + window-exact `micro=2` dropout + `0` `state_dict` key diff) + `1.2B` frontier smoke check + `20` clocked steps.
  - **Pre-Packed All-4-Ladder-Shape 200-Step `BAAB` Parity Run (On Deck for `Job 12` `0 s`-Gap Launch)**: `/workspace/sr59_a10_all4_ladder_v10.tar.gz` (`154,025 B`, SHA-256 `2a832cdda17f49e80e15dc982816340444a6abfd2663cbfb37978fe369ba48c8`):
    - Full 4-arm `BAAB` across `130M`, `300M`, `520M` (`15` warmup + `20` timed steps/arm) + `1.2B` 8-row frontier + 4-arm `BAAB` x 200-step `seed=0` parity + step-20 segment resume + `dev` score.
  - **Pre-Packed Merge-Ready Clean Ladder Drop-In (`sr-59/a10_prod/`)**: `/workspace/sr59_a10_prod_v10.tar.gz` (`135,650 B`, SHA-256 `f0ce2dc903ae876fd1d5af4840f02a9761fa93fcd41596ba328075d2abcb5208`):
    - Zero benchmark overhead (`0` diff to `model.py`), end-to-end verified on real peer modules (`0.0` FP32 fwd diff, `<= 8.5e-14` bwd grad diff) across `A5` (`install_a10_g8_bridge`), `A6` (`mlp_core_sac_mm` + `+1.17 GiB` slab -> `8x sac_mm_ns + 10x sac_mm` = `67.93 GiB <= 68.0 GiB` + `USE_A6_MLP`/`v2_base` + `SAVES_ACT` guard), `A9` (`wg._sr27_pre_mlp_cb()` + `blk._sr27_ag_cb()`), and `A11` (`sac_full_attn_pre`/`sac_full_attn_post` + `install_a11_sr63_bridge` + `v2` zero-copy `+10.63 GiB` / `v1` `+12.50 GiB` `GraphedTrunkEngine` HBM budget -> `18x sac_post` = `67.57 GiB <= 68.0 GiB`, `warmup == capture` plan, and `0 B` overhead when `--cuda_graphs 0` / `NANOTB_CUDA_GRAPHS_CKPT=0`).
  - **Branches**: `origin/sr-59/a10-12b-ckpt-policy`, `origin/sr-59/a10_all4_smoke_v10`, `origin/sr-59/a10_all4_ladder_v10`, `origin/sr-59/a10_prod`
