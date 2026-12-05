# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py` @ `bf3330b89`) and `@sr-59` (Part C `sr59_ckpt_policy.py` @ `d9fe45558`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `3,647 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `sr-53/v2-g1-hd128-w8`.

## Hypothesis & Exact-Math Design (`sr43_sac_ckpt.py`)
1. **Root cause of `+4.47 GiB/layer` uncheckpointed HBM bloat (`k11` exceeding `79.2 GiB`)**:
   - In `M._MLP_POST_NORMED`, AOTAutograd's `min_cut_rematerialization_partition` saves **three FP32 `[32768, 5696]` intermediates (`2,136 MiB/layer`) + BF16 `act` (`356 MiB/layer`) = `2,620 MiB/layer` (`46.1 GiB` across 18 layers)**.
   - In `M._ATTN_POST`, AOTAutograd saves FP32 `sigmoid` (`256 MiB`) + FP32 `attn_out.float()` (`256 MiB`) + BF16 `gated` (`128 MiB`) = `640 MiB/layer` instead of BF16 `gate_raw` (`128 MiB/layer`).
2. **Zero-GEMM-Replay Custom Autograd Ops (`0.0` ULP diff vs AOTAutograd)**:
   - `_SacMmAttnPostFn` (`sac_mm_attn_post`): saves only `(attn_2d, q_in, gate_raw_bf16, wo_gate, wo)` (`-512 MiB/layer = -9.0 GiB` across 18 layers, `0` GEMM replay).
   - `_SacMmLinearSwigluFn` (`sac_mm_linear_swiglu`): saves only `(m_h, gate_bf16, up_bf16, wg, wu, wd)` (`840 MiB/layer` vs `2,620 MiB/layer` = `-1,780 MiB/layer = -31.29 GiB` across 18 layers and `~200 GiB/step` less FP32 HBM traffic, `0` GEMM replay).
3. **Ascending-`NB` Knapsack Hybrid (`sac{M}_post{K}` / `sac_post` / `mlp_only` / `sac_mm`)**:
   - Checkpointing early sliding `_pre` in ascending `BlockAttnRes` depth (`NB=1..3` first: `sac_post` = `_torch_ckpt(_pre, preserve_rng_state=False)` + uncheckpointed `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`) saves `805 MiB/layer` at `6.85M` MACs/tok (`4.25x` fewer FLOPs/MiB than checkpointing MLP and `3.5x` less `BlockAttnRes` HBM replay than top layers), while keeping top layers (`L12..L17`) and full-attention layers (`L3, L9, L15`) on `sac_mm` so top activations free immediately at backward entry (`0` `wo_gate`/`wo`/`wg`/`wu`/`wd` GEMM replay on all 18 layers).

## Active Queued Submission (Job 3 via `withdraw.sh` from Job 2 — 60s 8-GPU Smoke v3, `Rules 9 & 10`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/`)
- **Tarball**: `/workspace/a10_partb_smoke_v3.tar.gz`
- **SHA256**: `0825397bc6cdf1073a18875c85b6fb62e13a577376e33bdfdbfe3aecb364232f` (`128,121` bytes, `{"smoke": true, "test_time_adaptation": false}`)
- **Pre-Run Fixes in `v3` vs `v2`**:
  - Unconditional `/tmp` override for `TMPDIR`/`TEMP`/`TMP`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` + `cpp_cache_precompile_headers=False` (preventing judge `noexec` FUSE `header_CxxBuild` `EPERM` at `1.2B`), while preserving `_orig_judge_tmp` around `DP.build_sandbox_frac_store(...)` so tokenized memmaps stay on judge NVMe.
  - Direct CPU `model.load_state_dict(init_sd)` in `_restore_seed0` (`-4.8 GiB` peak GPU HBM spike eliminated), ascending-`NB` `build_hybrid_plan` synced from `parity200`, `sac_post` + `sac15_post3` added to 8-mode frontier (`legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac8_post10`, `sac12_post6`, `sac15_post3`, `sac_mm`), and `torch._dynamo.reset()` + `size="130m"` kernel restore before the 60s `130M` run.
- **Expected GPU Result**:
  - Step-1 `|dLoss| <= 1e-4` across `legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac8_post10`, `sac12_post6`, `sac15_post3`, `sac_mm` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768, qk_l2_clip=16.0`).
  - Lower `ms/step` (`~3,000–3,220 ms/step` vs `~3,647 ms/step` `legacy_split` `gd_g1h128` baseline = `~1.13x–1.21x` faster at `1.2B`) within `~58–68 GiB` peak HBM (anchored to `33.67 GiB` live `1.2B` `legacy_split` HBM).

## Pre-Packed Next Submission (200-Step `1.2B` Timing, Parity & Step-100 Resume Run, `Rules 3, 10 & 12`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/`)
- **Tarball**: `/workspace/a10_partb_parity200.tar.gz`
- **SHA256**: `b2f9523c9db30e154b447fdb482e9882257ffbf543a8521a9fb682d8985791eb` (`134,151` bytes, `{"test_time_adaptation": false}`, `9,000 s` default budget)
- **Harness (`sr43_parity200.py` + `train.py`)**:
  1. **Rule 12(a)**: Rank-0 guarded (`sr-48` `try/except` + `broadcast_object_list`) FP32 fwd/bwd unit test (`hd=64` & `hd=128`, `0.0` diff).
  2. **Worst-case 8-rank HBM calibration**: Rank-symmetric single-32K-doc (`zero internal eos_id`) + dense `cat=6` (`full TF-MTP-{2,3}`) probe across `legacy_split`, `fused_split`, `k11`, `mlp_only`, `sac_post`, `sac6_post12`, `sac8_post10`, `sac10_post8`, `sac12_post6`, `sac15_post3`, `sac_mm` (`pred_gb > 72.0` `all_reduce(MAX)` OOM guard; selects highest-tier Part B mode with `alloc_gb <= 69.5 GiB`, `reserved_gb <= 76.0 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **Rule 12(b,c) Run A**: 200-step `seed=0` `legacy_split` (`v1_130m + gd_g1h128`) baseline with `max`-over-ranks `ms/step` (median over steps `21..200`) and step-100 sharded checkpoint snapshot.
  4. **Rule 12(e) Resume Check**: Loads step-100 sharded checkpoint on CPU (`sr-37` zero-GPU-spike `load_state_dict`), switches to `selected_mode`, verifies `state_dict` keys unchanged and steps `101..105` `|dLoss| <= 1e-4`.
  5. **Rule 12(b,c,d) Run B & Judge Scoring**: Resets to `seed=0` on CPU, runs clocked 200-step `train.py` under `selected_mode`, emits `[sr43_a10_summary]` + `sr43_a10_parity200_report.json`, and saves final `model.pt` for `nanotb.score` (`torch.inference_mode()`).
- **Local Verification Completed**:
  - `preflight.py`: PASS (`files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train`, `grad_modes = 0.0`).
  - 2-rank DDP `SR43_FORCE_PARITY_AB=1` end-to-end test: all 11 modes `wc_step1_dloss = 0.0`, resume `step101_abs_dloss = 0.0`, `state_dict_keys_unchanged = True`, Run A vs Run B `max_abs_dloss = 0.0`.
  - `python3 -m nanotb.score --stateless --max-window 512`: `causal_check = True` (`max_diff = 0.0`), `stateless_check = True` (`max_diff = 0.0`).

## Immediate Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 3` at `>= 5 min` intervals (`Rule 8`).
2. As soon as Smoke Job 3 finishes, inspect `sandboxctl output 3`, immediately submit `/.pumpkin/bin/sandboxctl call train /workspace/a10_partb_parity200.tar.gz`, and post smoke + 200-step Rule 12 report in `#aad67c1`.
