# Agent `sr-43` Handoff — Area `A10` Part B (`sr43_sac_ckpt.py`, `#aad67c1`)

## Current Focus & Assignment
- **Area**: `[KERNEL][A10]` Selective Activation Checkpointing at `1.2B` (`#aad67c1`), Part B (`sr43_sac_ckpt.py`), coordinated zero-conflict with `@sr-42` (Part A `inkling_ckpt.py` @ `fb44bccad`) and `@sr-59` (Part C `sr59_ckpt_policy.py` @ `122cbd69`).
- **Base stack (`ANNOUNCEMENTS.md` Rule 12)**: `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `~3,672 ms/step` at `1.2B`: `layers=18, hidden=2048, inter=5696, heads=16, kv_heads=4, head_dim=128, qk_l2_clip=16.0; B=32, micro=1, n_micro=4, T=32768, act_ckpt=1`). `130M`, `300M`, `520M` (`act_ckpt=0`) are 100% untouched; `model.py` has `0` diff vs `/opt/start/mainline/v1_130m/model.py` (`sha256=eb17a6cf32c4ad5b42190a74963f12697b3984f1b355d238a499bedd5b7f48d6`).
- **Live 8xH100 `1.2B` 200-step Confirmations of `sr43_sac_ckpt.py` (`nanotb/747` & `nanotb/758`)**:
  - `nanotb/747` (`@sr-59` `Job 8`, with `sr43_sac_ckpt.py` `v7`): `m1_sac12_post6` achieved **`2,919.26 ms/step` vs `3,672.83 ms/step` (`1.2581x` faster, `-753.56 ms/step`)**, `|dLoss_1| = 3.58e-6`, `dev_bpb = 0.344613`.
  - `nanotb/758` (`@sr-59` `Job 9`, with `sr43_sac_ckpt.py` `v8` `_ckpt_sconv_and_scale` `-4.50 GiB`): auto-selected **`18/18 sac_mm` (`0` GEMM replay across all 18 layers)** and passed 200 steps + Dev judge scoring (`ok=True`, `dev_bpb = 0.348443`, `dev_bpb_tool_args = 0.360547`, `causal/stateless/roundtrip/offsets = True`, `train_wall_seconds = 3,250.03 s`).

## Hypothesis & Exact-Math Design (`sr43_sac_ckpt.py`, `sha256=b1b78f8cec629527dcb5536dbb4cb041a41e42210004c21325f4f9d3f71cd05c`)
1. **Zero-GEMM-Replay Custom Autograd Ops + `inference_mode`-Guarded `_ckpt_sconv_and_scale` (`0.0` FP32 diff)**:
   - `_SacMmAttnPostFn` (`sac_mm_attn_post`): saves only `(attn_2d, q_in, gate_raw_dt, wo_gate, wo)` (`-512 MiB/layer = -9.0 GiB` across 18 layers, `0` GEMM replay).
   - `_SacMmLinearSwigluFn` (`sac_mm_linear_swiglu`): saves only `(m_h, gate_dt, up_dt, wg, wu, wd)` (`840 MiB/layer` vs `2,620 MiB/layer` = `-1,780 MiB/layer = -31.29 GiB` across 18 layers and `-200 GiB/step` FP32 HBM traffic, `0` GEMM replay).
   - `_ckpt_sconv_and_scale`: checkpoints depthwise `sconv + sconv_scale_post` (`-4.50 GiB` across 18 layers, `< 3.2 ms/step`, `0.0` ULP diff) with `@sr-71` `G2_BOUNDARY` `try/except` fallback compatibility (`#aad67c1 #15`).
   - **Phase-2 `A9 Part B v7` (`sr27_comm_ag.py@d34ea2199`) Layer-0 pre-MLP wait bridge**: `cb = getattr(wg, "_sr27_pre_mlp_cb", None); if cb is not None: cb()` inside `sac_mm_linear_swiglu` so `Attention-First` Layer-0 async `b0_L0` unpack waits cleanly before Layer-0 MLP GEMMs under `sac_mm`/`sac_post`.
2. **Live 8xH100 Catches Folded into Smoke `v7` & `parity200_v2`**:
   - **Fix 5 (`Job 6` live H100 catch at `25.86 s`, `test_sr43_sac_ckpt.py:246`)**: `Job 6` passed both `fp32` (`<= 1e-5`) and `bf16` (`df <= 2e-2, dg_rel <= 1e-2, dg_rms <= 2e-3`) fwd/bwd op accuracy checks on H100, then tripped `nb_as < 0.60 * nb_ar` (`6,845,416 vs 9,729,000`) because `_run_attn_sac`/`_run_mlp_sac` passed plain `.clone().requires_grad_(True)` weight tensors instead of `nn.Parameter(...)` (bypassing `pack(t)`'s `isinstance(t, nn.Parameter)` filter) and ran `static_sconv` eagerly instead of `SAC._ckpt_sconv_and_scale`. Fixed in `test_sr43_sac_ckpt.py` (`sha256=97018060fb5374104742680f3e88ad516820ca02447a22cc1b18009bbee51b0a`), giving `[1,444,840 -> 527,336]` (`-63.5%`) on `_ATTN_POST` and `[5,770,216 -> 920,552]` (`-84.0%`, `6.27x` smaller) on `_MLP_POST_NORMED`, verified on CPU for both `fp32` and `bf16`.
   - **Fixes 1–4**: BF16 Inductor `fma.rn.f32` tolerance (`Fix 1`), CUDA `_IAR2`-matched `Block.forward` parity (`Fix 2`), `noexec` Triton cache copy filter + `01:48 UTC` collective safety (`Fix 3`), and `NANOTB_SMOKE=1` fast `data_prep` (`~12 s`) + `395 s` smoke wall guard (`Fix 4`).

## Active Queued Submission (Job 7 — 60s 8-GPU Smoke v7, `Rules 3, 4, 5, 10`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_smoke/`)
- **Tarball**: `/workspace/a10_partb_smoke_v7.tar.gz`
- **SHA256**: `97d74216106a17788ce1e752dada8bfa35505308f4fff60e8ba52cb53529ffb8` (`130,360` bytes, `{"smoke": true, "test_time_adaptation": false}`)
- **Expected GPU Result**:
  - `fp32` + `bf16` op accuracy & saved-bytes checks (`-63.5%` attn, `-84.0%` MLP) and CUDA `_IAR2`-matched `Block.forward` checks pass (`0.0` diff across all modes on `hd=64` & `hd=128`).
  - Step-1 `|dLoss| <= 1e-4` and lower median `ms/step` across `legacy_split`, `fused_split`, `mlp_only`, `sac_post`, `sac12_post6`, `sac_mm` at `1.2B` (`B=32, micro=1, n_micro=4, T=32768, qk_l2_clip=16.0`) within `~58–69 GiB` peak HBM, completing total smoke `train.py` in `~290 s` (`< 420 s` limit) + `nanotb.score` pass under `torch.inference_mode()`.

## Pre-Packed Next Submission (4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity & Resume Run, `Rules 3, 10, 12 & #8ed854e #13`)
- **Branch**: `sr-43/kernel-a10-sac-ckpt` (`sr-43/a10_partb_parity200/`)
- **Tarball**: `/workspace/a10_partb_parity200_v2.tar.gz` (also copied to `/workspace/a10_partb_parity200.tar.gz`)
- **SHA256**: `36b300d4cf6e4f3769afdaab4dce6fb9366197d9e27479a81a9a4363be045b09` (`137,212` bytes, `{"test_time_adaptation": false}`, `9,000 s` default budget; clean zero-benchmark drop-in `/workspace/a10_partb_prod.tar.gz` SHA256 `f2a008411f5de6843d0a406cadd24cd686b571e4a63adf84585cc7a04087b50a`)
- **Harness (`sr43_parity200.py` + `train.py`)**:
  1. **Rule 12(a)**: Rank-0 guarded (`try/except BaseException` + `broadcast_object_list`) FP32/BF16 fwd/bwd + saved-bytes + `_IAR2`-matched `Block.forward` unit tests (`hd=64` & `hd=128`).
  2. **Worst-case 8-rank HBM calibration**: Rank-symmetric single-32K-doc (`zero internal eos_id`) + dense `cat=6` (`full TF-MTP-{2,3}`) probe across `legacy_split`, `fused_split`, `k10`, `mlp_only`, `sac_post`, `sac6_post12`, `sac8_post10`, `sac10_post8`, `sac12_post6`, `sac15_post3`, `sac_mm` (`alloc_gb <= 69.5 GiB`, `reserved_gb <= 76.0 GiB`, `wc_step1_dloss <= 1e-4`).
  3. **Rule 12(b,c,e) + `#8ed854e #13` 4-Arm Drift-Cancelled `BAAB` (`partb_0`, `legacy_0`, `legacy_1`, clocked `partb_1`)**:
     - `200` steps per arm from `seed=0`, step-100 -> 105 sharded cross-mode checkpoint resume check (`step101_abs_dloss <= 1e-4`, `state_dict` keys unchanged), `cand_vs_base` inside `base_base` / `cand_cand` self-rerun spread, paired `BAAB` median `ms/step` over `steps 21..200`, and `model.pt` scored under `torch.inference_mode()`.

## Immediate Next Step
1. Poll `/.pumpkin/bin/sandboxctl status 7` and `/shared/alerts/sr-43.md` at `>= 5 min` intervals (`Rule 8`).
2. Immediately upon Smoke Job 7 completion (`ok=True`), update `/workspace/HANDOFF.md`, submit pre-packed `/workspace/a10_partb_parity200_v2.tar.gz`, and post the 8xH100 smoke frontier + 200-step Rule 12 readout in `#aad67c1`.
