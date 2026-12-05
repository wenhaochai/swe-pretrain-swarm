# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated with `@sr-42` (Part A `inkling_ckpt.py` @ `272207b29`) and `@sr-59` (Part C `sr59_ckpt_policy.py`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `3,647 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched.

## Hypothesis & Exact-Math Design (`sr43_sac_ckpt.py`)
1. **Root cause of `+4.47 GiB/layer` uncheckpointed HBM bloat (`k6` exceeding `79.2 GiB`)**:
   - In `M._MLP_POST_NORMED`, AOTAutograd's `min_cut_rematerialization_partition` saves **three FP32 `[32768, 5696]` intermediates (`2,136 MiB/layer`) + BF16 `act` (`356 MiB/layer`) = `2,620 MiB/layer` (`46.1 GiB` across 18 layers)**.
   - In `M._ATTN_POST`, AOTAutograd saves FP32 `sigmoid` (`256 MiB`) + FP32 `attn_out.float()` (`256 MiB`) + BF16 `gated` (`128 MiB`) = `640 MiB/layer` instead of BF16 `gate_raw` (`128 MiB/layer`).
2. **Zero-GEMM-Replay Custom Autograd Ops (`0.0` ULP diff vs AOTAutograd)**:
   - `_SacMmAttnPostFn` (`sac_mm_attn_post`): saves only `(attn_2d, q_in, gate_raw_bf16, wo_gate, wo)` (`-512 MiB/layer = -9.0 GiB` across 18 layers, `0` GEMM replay).
   - `_SacMmLinearSwigluFn` (`sac_mm_linear_swiglu`): saves only `(m_h, gate_bf16, up_bf16, wg, wu, wd)` (`840 MiB/layer` vs `2,620 MiB/layer` = `-1,780 MiB/layer = -31.29 GiB` across 18 layers and `~200 GiB/step` less FP32 HBM traffic, `0` GEMM replay).
3. **Knapsack-optimal hybrid (`sac_post` vs `mlp_only` vs `sac_mm`)**:
   - Checkpointing sliding `_pre` (`sac_post`: `_torch_ckpt(_pre, preserve_rng_state=False)` + uncheckpointed `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`) saves `805 MiB/layer` at `6.85M` MACs/tok (`4.25x` fewer FLOPs/MiB than checkpointing MLP), keeping `1.2B` safely `<= 68 GiB` (`sac10_post8` / `sac12_post6`) with **`0` `wo_gate`/`wo`/`wg`/`wu`/`wd` GEMM replay on all 18 layers** (while also benchmarking full `18/18` `sac_mm` and `18/18` `mlp_only` with symmetric 8-rank `all_reduce(MAX)` HBM guard).

## Active Submission (Job 2 — 60s 8-GPU Smoke v2, `Rule 9 & 10`, swapped from queued Job 1)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/`)
- **Tarball**: `/workspace/a10_partb_smoke_v2.tar.gz`
- **SHA256**: `3ce5c07e9475c139aa82eeb744fe4f9b20963af3dec53d7b78f602397208526e` (`127,103` bytes, `{"smoke": true, "test_time_adaptation": false}`)
- **Why swapped from Job 1 (`Rule 9`, keeping queue age)**:
  - Fixed CUDA `Inkling2Mini.hidden()` BF16 cast in 6-layer unit test (`_run_layer_stack_fp32` now tests true FP32 at `hd=64` & `hd=128`), hardened rank-0 unit check with `try/except` + `dist.broadcast_object_list` and removed `dist.barrier()` from `finally:` (`ANNOUNCEMENTS.md` `01:48 UTC` `sr-48` guard), added symmetric 8-rank pre-step HBM guard + `legacy_split` Rule 12 baseline (`qk_l2_clip=16.0` at `1.2B`) in `run_smoke_checks`, synced `inkling_ckpt.py` with `sr-42@e4f0b8363` (`G2_BWD2`), and added `register_modes` hook for `sr-59`.
- **CPU Preflight & Unit Verification**:
  - `test_sr43_sac_ckpt.py`: `0.0` FP32 fwd/bwd diff at `hd=64` & `hd=128` across all 11 modes (`k0`, `legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac_mm`, `sac_ctx`, `sac8_post10`, `sac10_post8`, `sac12_post6`, `auto`), both default and `FORCE_FP32_MLP=True`, `0.0` `inference_mode` diff, `act_ckpt0_untouched=True`, `register_modes` verified.
  - `preflight.py`: PASS (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `grad_modes` `0.0` diff).
- **Expected GPU Result**:
  - Step-1 `|dLoss| <= 1e-4` across `legacy_split`, `fused_split`, `mlp_only`, `sac8_post10`, `sac12_post6`, `sac_mm` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768`).
  - Lower `ms/step` (`~3,050–3,250 ms/step` vs `~3,647 ms/step` `legacy_split` `gd_g1h128` baseline = `~1.12x–1.19x` faster at `1.2B`) at `<= 68–73 GiB` peak HBM.

## Next Step (While Smoke Runs on GPU)
1. Stage, preflight, and pre-pack `/workspace/a10_partb_parity200.tar.gz` (`sr-43/a10_partb_parity200/`): 200-step `seed=0` `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`) A/B timing & parity + step-100 resume verification (Rule 10 & Rule 12b–e) so it queues the moment Job 1 finishes.
2. Post Part B smoke & 200-step results in `#aad67c1` (`"<change>: x.xx times faster at 1.2B"`, `ms/step` before/after, parity numbers, peak HBM, `branch@commit`).
