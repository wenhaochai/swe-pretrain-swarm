# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py` @ `fb44bccad`) and `@sr-59` (Part C `sr59_ckpt_policy.py` @ `3bc59aba6`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `3,647 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `/opt/start/mainline/v1_130m/model.py`.

## Hypothesis & Exact-Math Design (`sr43_sac_ckpt.py`)
1. **Root cause of `+4.47 GiB/layer` uncheckpointed HBM bloat (`k11` exceeding `79.2 GiB`)**:
   - In `M._MLP_POST_NORMED`, AOTAutograd's `min_cut_rematerialization_partition` saves **three FP32 `[32768, 5696]` intermediates (`2,136 MiB/layer`) + BF16 `act` (`356 MiB/layer`) = `2,620 MiB/layer` (`46.1 GiB` across 18 layers)**.
   - In `M._ATTN_POST`, AOTAutograd saves FP32 `sigmoid` (`256 MiB`) + FP32 `attn_out.float()` (`256 MiB`) + BF16 `gated` (`128 MiB`) = `640 MiB/layer` instead of BF16 `gate_raw` (`128 MiB/layer`).
2. **Zero-GEMM-Replay Custom Autograd Ops + `inference_mode`-Guarded `_ckpt_sconv_and_scale` (`0.0` FP32 diff)**:
   - `_SacMmAttnPostFn` (`sac_mm_attn_post`): saves only `(attn_2d, q_in, gate_raw_dt, wo_gate, wo)` (`-512 MiB/layer = -9.0 GiB` across 18 layers, `0` GEMM replay).
   - `_SacMmLinearSwigluFn` (`sac_mm_linear_swiglu`): saves only `(m_h, gate_dt, up_dt, wg, wu, wd)` (`840 MiB/layer` vs `2,620 MiB/layer` = `-1,780 MiB/layer = -31.29 GiB` across 18 layers and `~200 GiB/step` less FP32 HBM traffic, `0` GEMM replay).
   - `_ckpt_sconv_and_scale`: checkpoints lightweight depthwise `sconv + sconv_scale_post` (`-4.50 GiB` across 18 layers, `< 3.2 ms/step`, `0.0` ULP diff) with `@sr-71` `G2_BOUNDARY` `try/except` fallback compatibility (`#aad67c1 #15`).
3. **Live 8xH100 Catches Folded into Smoke `v5` & `parity200`**:
   - **Fix 1 (Job 3 live H100 catch, `test_sr43_sac_ckpt.py` Section 1)**: Kept strict `1e-5` absolute tolerance for `fp32`, and used `df <= 2e-2, dg_rel <= 1e-2, dg_rms <= 2e-3` for `N=2048` BF16 weight grads (`0.03125 / 19.125 = 1.63e-3` = `0.25` BF16 ULP from Inductor `fma.rn.f32` vs eager `_mlp_normed_and_sconv`).
   - **Fix 2 (`@sr-42` Job 5 live H100 catch `#aad67c1 #16`, `test_sr43_sac_ckpt.py` Section 2b)**: Kept `M._IAR2 = saved_iar2` when computing `out_ref, dh0_ref, pg_ref` (`use_ckpt=False`) and computed `out_ref_leg, dh0_ref_leg, pg_ref_leg` with `M._IAR2 = None` solely for `legacy_split` -> `0.0` diff across all active modes AND `legacy_split` when CUDA `_IAR2` is active.
   - **Fix 3 (`@sr-63 a2836aa53`, `train.py:save_submission_checkpoint`)**: Added `ignore=shutil.ignore_patterns("*.so", "*.lock", ".*")` when mirroring Triton `.cubin/.json/.ptx` cache back to `_orig_judge_triton` so `cuda_utils.so` is never copied onto `noexec` storage, plus `01:48 UTC` collective-safety (`dist.destroy_process_group()` outside `finally:`, rank-0 `try/except BaseException` + `broadcast_object_list`).
   - **Fix 4 (`nanotb/698` Judge `420 s` Smoke Hard-Kill Guard, Smoke `v6`)**: When `NANOTB_SMOKE == "1"`, `data_prep.py` skips `.jsonl.gz` decompression (`extra_gz_p=[]`, `fit_docs=512`, `eff_frac=0.01` on uncompressed `/data/train/tokens.bin` -> `~12 s` vs `~160 s`, leaving `smoke=false` runs 100% untouched), `test_sr43_sac_ckpt.run_smoke_checks` enforces `proc_deadline_s=300.0` from `t_proc0`, and `train.py` sets `hard_wall_s=395.0` (`wall_stop_s=375.0`, checked every 2 steps).

## Active Queued Submission (Job 6 hot-swapped from Job 5 via `withdraw.sh` — 60s 8-GPU Smoke v6, `Rules 3, 4, 9, 10`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/`)
- **Tarball**: `/workspace/a10_partb_smoke_v6.tar.gz`
- **SHA256**: `a851e33aedcd3b79fa432c55e84508db6277fa2d0fc7d574bc4a48496d868da2` (`130,014` bytes, `{"smoke": true, "test_time_adaptation": false}`)
- **Expected GPU Result**:
  - `fp32` + `bf16` op checks and CUDA `_IAR2`-matched `Block.forward` checks pass (`0.0` diff across all modes on `hd=64` & `hd=128`).
  - Step-1 `|dLoss| <= 1e-4` and lower median `ms/step` across `legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac12_post6`, `sac_mm` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768, qk_l2_clip=16.0`) within `~58–65 GiB` peak HBM, completing total smoke `train.py` in `~255 s` (`< 420 s` limit) + `nanotb.score` pass under `torch.inference_mode()`.

## Pre-Packed Next Submission (4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity & Resume Run, `Rules 3, 10, 12 & #8ed854e #13`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/`)
- **Tarball**: `/workspace/a10_partb_parity200.tar.gz`
- **SHA256**: `3daeb58823bbdb05715d1ebdd3a3b81e98b038ebfd8083295e270284400f94a3` (`137,078` bytes, `{"test_time_adaptation": false}`, `9,000 s` default budget; also includes 3-line Phase-2 `A9 Part B v7` `wg._sr27_pre_mlp_cb` Layer-0 pre-MLP wait bridge in `sac_mm_linear_swiglu`; clean zero-benchmark drop-in `/workspace/a10_partb_prod.tar.gz` SHA256 `e79ca94088bd7234239781c5a155b8b26b803c5456d6bdc27df796ddaa1a6369`)
- **Harness (`sr43_parity200.py` + `train.py`)**:
  1. **Rule 12(a)**: Rank-0 guarded (`try/except BaseException` + `broadcast_object_list`) FP32/BF16 fwd/bwd + `_IAR2`-matched `Block.forward` unit tests (`hd=64` & `hd=128`).
  2. **Worst-case 8-rank HBM calibration**: Rank-symmetric single-32K-doc (`zero internal eos_id`) + dense `cat=6` (`full TF-MTP-{2,3}`) probe across `legacy_split`, `fused_split`, `k10`, `mlp_only`, `sac_post`, `sac6_post12`, `sac8_post10`, `sac10_post8`, `sac12_post6`, `sac15_post3`, `sac_mm` (`alloc_gb <= 69.5 GiB`, `reserved_gb <= 76.0 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **Rule 12(b,c,e) + `#8ed854e #13` 4-Arm Drift-Cancelled `BAAB` (`partb_0`, `legacy_0`, `legacy_1`, clocked `partb_1`)**:
     - `200` steps per arm from `seed=0`, step-100 -> 105 sharded cross-mode checkpoint resume check (`step101_abs_dloss <= 1e-4`, `state_dict` keys unchanged), `cand_vs_base` inside `base_base` / `cand_cand` self-rerun spread, paired `BAAB` median `ms/step` over `steps 21..200`, and `model.pt` scored under `torch.inference_mode()`.

## Immediate Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 6` and `/shared/alerts/sr-43.md` at `>= 5 min` intervals (`Rule 8`).
2. Immediately upon Smoke Job 6 completion (`ok=True`), update `/workspace/HANDOFF.md`, submit pre-packed `/workspace/a10_partb_parity200.tar.gz`, and post the 8xH100 smoke frontier + 200-step Rule 12 readout in `#aad67c1`.
