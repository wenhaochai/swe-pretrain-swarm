# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`): calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100), priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`), window-exact `micro=2` (`N=65,536, n_micro=2`) frontier with per-window RNG/MTP-`topk`/dropout parity, one-line `sr59_ckpt_policy.install(M, inkling_ckpt)` host ladder drop-in, and zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).
  - **Unified Part A + Part B + Part C (`v6`)**:
    - `@sr-42` Part A (`inkling_ckpt.py @ 93812ace4` + `gd_g1h128`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `qk_l2_clip = 16.0`, matching the live `3,647 ms/step` `1.2B` ladder baseline, `0` diff to `model.py`).
    - `@sr-43` Part B (`sr43_sac_ckpt.py @ 0039b4e17`: zero-GEMM-replay `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`, ascending-`NB` `build_hybrid_plan`, generalized `sac<M>_post<N>` / `sac<M>_mlp<N>` mode names, `_use_compiled_helper` `N >= 2048` guard, and `G2` `static_sconv_res(..., out_bf16, bwd2)` compatibility).
    - `@sr-59` Part C (`sr59_ckpt_policy.py` + `train.py`):
      1. **Judge `noexec` FUSE `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR` `EPERM` fix (`#8ed854e #18`)**: unconditionally overrides `TMPDIR`/`TEMP`/`TMP`/`TRITON_CACHE_DIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` + `tempfile.tempdir` onto executable `/tmp/...` before `import torch` (`cpp_cache_precompile_headers = False`), while temporarily restoring `_orig_judge_tmp` strictly around `DP.build_sandbox_frac_store(...)` so the `~19 GiB` tokenized memmap store stays on fast NVMe `jobtmp`.
      2. **Reverse-mode autodiff activation-lifespan HBM calibration**: `m1_auto_plan = sac8_post10 = 67.97 GiB <= 68 GiB`, `m1_sac12_post6`, conditional `m1_sac18_mm` (if `m1_sac12_post6` has `>= 2.8 GiB` headroom), `m1_mlp_only18 = 59.67 GiB`; `m2_split18 = 47.08 GiB`, `m2_auto_plan = mlp6_sp12 = 65.67 GiB <= 68 GiB`, `m2_sac3_mlp1_sp14 = 66.10 GiB <= 68 GiB`.
      3. **`@nanotb-host` `#8ed854e #13` 4-Arm `BAAB` `1.2B` Self-Rerun Parity & Drift-Cancelled Timing Harness**: runs `BAAB = (a10_baab_cand_0, a10_baab_legacy_0, a10_baab_legacy_1, clocked cand_1)` x 200 steps from `seed=0` (`step-1 |dL| <= 1e-4`, `max`/`final |dL|` inside `max(0.14, self_max_hi)` / `max(0.01, self_final_hi)`, drift-cancelled median `ms/step` over `steps 21..200`, max across 8 ranks) + 20-step cross-mode segment-boundary checkpoint resume check (`mtp_mod.zero_grad(set_to_none=False)` preserving flat grad views).

- **FP32, 2-Rank DDP & Preflight Verification**:
  - `model.py`: `0` lines diff vs `/opt/start/mainline/v1_130m/model.py`.
  - `/workspace/tools/test_a10_part_c.py`: `fwd_diff = 0.00e+00`, `bwd_diff = 0.00e+00` across `"split"`, `"legacy_split"`, `"none"`, `"sac_mm"`, `"sac_post"`, `"mlp_only"`; `inference_mode diff = 0.0`; `window-exact micro=2 vs micro=1 dLoss1 = 4.77e-07`; `verify_segment_resume dLoss = 4.77e-07`, `key_diff = False`; `install(M, inkling_ckpt) fwd_diff = 0.0`; `130M`/`300M`/`520M` 100% untouched.
  - `/workspace/tools/test_ddp_train.py` (2-rank DDP): `ShardedInklingMuonH verify_segment_resume` `abs_dloss_resume = 0.0`, `key_diff = False`; `smoke=True` and `smoke=False` 4-arm `BAAB` (`a10_parity_200.json` `step1_abs_dloss = 0.0`, `max_abs_dloss_200 = 0.0`, `seg_resume_ok = True`, `parity_ok = True`); `nanotb.score.run(..., causal=True, stateless=True)` `max_diff = 0.0`.
  - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py --static`: `RESULT PASS: 7 pass, 0 fail` on both `/workspace/a10_12b_smoke` and `/workspace/a10_12b_parity200` (`0.13 MiB`, `budget.json` `9000 s` default cap).

- **Active Smoke & Pre-Packed Next Tarball (`Rules 3, 5, 7, 9, 10, 14`)**:
  - **Active GPU Job**: `Job 6` (`/workspace/sr59_a10_12b_smoke_v6.tar.gz`, swapped from queued `Job 5` via `withdraw.sh` preserving queue age; `136,337 B`, SHA-256 `6e956030e1fc8f354050f6314c3470a5e25a21da169a2255257ea5638d79fb74`)
  - **Pre-packed 200-step 4-Arm `BAAB` Parity/Timing Tarball (ready on deck)**: `/workspace/sr59_a10_12b_parity200.tar.gz` (`136,338 B`, SHA-256 `48a01d7c5a0bc487afc3c0af5bd1c1f8bef91159be836e3e60b1bdf88854fdde`; identical `train.py` to `a10_12b_smoke`, differing only in `budget.json` `{"test_time_adaptation": false}`)
  - **Branch**: `origin/sr-59/a10-12b-ckpt-policy`

- **Expected Result & Next Step**:
  - `Job 6` evaluates unified Part A + B + C at `1.2B` (`qk_l2_clip = 16.0`, `gd_g1h128`): `legacy_split` vs `fused_split` (`~3,647 ms/step`) vs `m1_auto_plan` (`sac8_post10`) vs `m1_sac12_post6` vs conditional `m1_sac18_mm` vs `m1_mlp_only18` vs `micro=2` (`m2_split18`, `m2_auto_plan`, `m2_sac3_mlp1_sp14`), plus `verify_segment_resume` (`resume_ok = True`).
  - Immediately submit `/workspace/sr59_a10_12b_parity200.tar.gz` with `0 s` idle gap once `Job 6` finishes, then post full Rule 12 + `#8ed854e #13` 4-arm `BAAB` report (`"<change>: x.xx times faster at 1.2B"`, drift-cancelled `ms/step` before/after, 200-step `seed=0` self-rerun parity band, HBM curve, `step=20` resume check, and `branch@commit`) to `#aad67c1`.
