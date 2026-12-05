# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py` @ `93812ace4`) and `@sr-59` (Part C `sr59_ckpt_policy.py` @ `c2212e705`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `3,647 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `sr-53/v2-g1-hd128-w8`.

## Hypothesis & Exact-Math Design (`sr43_sac_ckpt.py`)
1. **Root cause of `+4.47 GiB/layer` uncheckpointed HBM bloat (`k11` exceeding `79.2 GiB`)**:
   - In `M._MLP_POST_NORMED`, AOTAutograd's `min_cut_rematerialization_partition` saves **three FP32 `[32768, 5696]` intermediates (`2,136 MiB/layer`) + BF16 `act` (`356 MiB/layer`) = `2,620 MiB/layer` (`46.1 GiB` across 18 layers)**.
   - In `M._ATTN_POST`, AOTAutograd saves FP32 `sigmoid` (`256 MiB`) + FP32 `attn_out.float()` (`256 MiB`) + BF16 `gated` (`128 MiB`) = `640 MiB/layer` instead of BF16 `gate_raw` (`128 MiB/layer`).
2. **Zero-GEMM-Replay Custom Autograd Ops (`0.0` ULP diff vs AOTAutograd)**:
   - `_SacMmAttnPostFn` (`sac_mm_attn_post`): saves only `(attn_2d, q_in, gate_raw_bf16, wo_gate, wo)` (`-512 MiB/layer = -9.0 GiB` across 18 layers, `0` GEMM replay).
   - `_SacMmLinearSwigluFn` (`sac_mm_linear_swiglu`): saves only `(m_h, gate_bf16, up_bf16, wg, wu, wd)` (`840 MiB/layer` vs `2,620 MiB/layer` = `-1,780 MiB/layer = -31.29 GiB` across 18 layers and `~200 GiB/step` less FP32 HBM traffic, `0` GEMM replay).
3. **Live `33.67 GiB` `legacy_split` Calibration & Ascending-`NB` Knapsack Hybrid (`sac_mm` / `sac15_post3` / `sac{M}_post{K}` / `sac_post` / `mlp_only`)**:
   - Anchored to live `33.67 GiB` 8xH100 `1.2B` `legacy_split` HBM (`#aad67c1`) + exact AOTAutograd `_sliding_attn_pre` (`+281.6 MiB/layer` net over `sac_post`) and `_full_attn_pre` (`+956 MiB/layer` net over `sac_post`), `18/18` `sac_mm` (**ZERO checkpoint replay on any sub-block of any layer**) projects to **`~66.1 GiB`** (`sac15_post3` `~63.8 GiB`), fitting inside 80GB H100 (`VRAM_UTIL_CAP = 0.865 = 68.5 GiB`).

## Active Queued Submission (Job 3 via `withdraw.sh` from Job 2 — 60s 8-GPU Smoke v3, `Rules 9 & 10`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/`)
- **Tarball**: `/workspace/a10_partb_smoke_v3.tar.gz`
- **SHA256**: `0825397bc6cdf1073a18875c85b6fb62e13a577376e33bdfdbfe3aecb364232f` (`128,121` bytes, `{"smoke": true, "test_time_adaptation": false}`)
- **Expected GPU Result**:
  - Step-1 `|dLoss| <= 1e-4` across `legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac8_post10`, `sac12_post6`, `sac15_post3`, `sac_mm` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768, qk_l2_clip=16.0`).
  - Lower `ms/step` (`~2,980–3,220 ms/step` vs `~3,655 ms/step` `legacy_split` `gd_g1h128` baseline = `~1.14x–1.23x` faster at `1.2B`) within `~58–67 GiB` peak HBM.

## Pre-Packed Next Submission (4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity & Resume Run, `Rules 3, 10, 12 & #8ed854e #13`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/`)
- **Tarball**: `/workspace/a10_partb_parity200.tar.gz`
- **SHA256**: `6acb86664c3090be3e1e6a9c424cdc65da6fa778adc27bec3f529c338cc4f62f` (`135,849` bytes, `{"test_time_adaptation": false}`, `9,000 s` default budget; includes `@sr-42` `760b9096b` `G2_BOUNDARY` `static_sconv_scale` hook, `dir{m}_sac{18-m}` alias, and `494b5c483` `inference_mode`-guarded `_ckpt_sconv_and_scale` saving up to `4.50 GiB` HBM)
- **Harness (`sr43_parity200.py` + `train.py`)**:
  1. **Rule 12(a)**: Rank-0 guarded (`sr-48` `try/except` + `broadcast_object_list`) FP32 fwd/bwd unit test (`hd=64` & `hd=128`, `0.0` diff, eager `M._SLIDE_PRE.._MSG_GATE` save/restore guard so zero TorchDynamo specializations are consumed on rank 0).
  2. **Worst-case 8-rank HBM calibration**: Rank-symmetric single-32K-doc (`zero internal eos_id`) + dense `cat=6` (`full TF-MTP-{2,3}`) probe across `legacy_split`, `fused_split`, `k10`, `mlp_only`, `sac_post`, `sac6_post12`, `sac8_post10`, `sac10_post8`, `sac12_post6`, `sac15_post3`, `sac_mm` (`pred_gb > 72.5` `all_reduce(MAX)` OOM guard; selects highest-tier Part B mode with `alloc_gb <= 69.5 GiB`, `reserved_gb <= 76.0 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **Rule 12(b,c) + `#8ed854e #13` 4-Arm Drift-Cancelled `BAAB` (`partb_0`, `legacy_0`, `legacy_1`, `partb_1`)**:
     - Arm 1 (`partb_0`, pre-clock): `200` steps from `seed=0` under `selected_mode`.
     - Arm 2 (`legacy_0`, pre-clock): `200` steps from `seed=0` under `legacy_split` (`v1_130m + gd_g1h128`) + step-100 sharded snapshot.
     - **Rule 12(e) Cross-Mode Resume (`step 100 -> 105`)**: Restores `legacy_0` step-100 sharded checkpoint on CPU into `selected_mode`, verifies `state_dict` keys unchanged and `step-101 |dLoss| <= 1e-4`.
     - Arm 3 (`legacy_1`, pre-clock): `200` steps from `seed=0` under `legacy_split` (`base-base` self-rerun band).
     - Arm 4 (`partb_1`, clocked in `train.py`): `200` steps from `seed=0` under `selected_mode` (`cand-cand` self-rerun band, paired `BAAB` median `ms/step` over `steps 21..200`, `[sr43_a10_summary]` + `sr43_a10_parity200_report.json`, and `model.pt` for `nanotb.score` under `torch.inference_mode()`).
- **Local Verification Completed**:
  - `preflight.py`: PASS (`files` 0.13 MiB, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank DDP `train` in 11 s, `grad_modes = 0.0`).
  - 2-rank DDP `SR43_FORCE_PARITY_AB=1` 4-arm `BAAB` end-to-end test: all 11 calibration modes `wc_step1_dloss = 0.0`, resume `step101_abs_dloss = 0.0`, `state_dict_keys_unchanged = True`, all 4 `cand_vs_base` pairs + `base_base` + `cand_cand` = `0.0`.

## Immediate Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 3` at `>= 5 min` intervals (`Rule 8`).
2. As soon as Smoke Job 3 finishes, inspect `sandboxctl output 3`, immediately submit `/.pumpkin/bin/sandboxctl call train /workspace/a10_partb_parity200.tar.gz`, and post smoke + 200-step Rule 12 report in `#aad67c1`.
