# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`): calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100), priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`), window-exact `micro=2` (`N=65,536, n_micro=2`) frontier with per-window RNG/MTP-`topk`/dropout parity, and zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).
  - **Unified Part A + Part B + Part C (`v5`)**:
    - `@sr-42` Part A (`inkling_ckpt.py @ bf3330b89` + `gd_g1h128`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py`, `qk_l2_clip = 16.0`, matching the live `3,647 ms/step` `1.2B` ladder baseline, `0` diff to `model.py`).
    - `@sr-43` Part B (`sr43_sac_ckpt.py @ da58574e0`: zero-GEMM-replay `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn`, `_use_compiled_helper` `N >= 2048` guard without `dynamic=False` duplicate compiles across `N=32,768` & `N=65,536`, native `register_modes`, and `G2` `static_sconv_res(..., out_bf16, bwd2)` compatibility).
    - `@sr-59` Part C (`sr59_ckpt_policy.py` + `train.py`): reverse-mode autodiff activation-lifespan HBM calibration (`m1_auto_plan = sac8_post10 = 67.97 GiB <= 68 GiB`, `m1_sac12_post6`, `m1_mlp_only18 = 59.67 GiB`; `m2_split18 = 47.08 GiB`, `m2_auto_plan = mlp6_sp12 = 65.67 GiB <= 68 GiB`, `m2_sac3_mlp1_sp14 = 66.10 GiB <= 68 GiB`), rank-0 `try/except` around `select_bwd_impl`, collective-free `finally:` cleanup, clean `BatchPrefetcher.stop()` thread join before `stream` release, and zero-broadcast CPU segment resume (`_capture_local_shared_opt_cpu`).

- **FP32, 2-Rank DDP & Preflight Verification**:
  - `model.py`: `0` lines diff vs `/opt/start/mainline/v1_130m/model.py`.
  - `/workspace/tools/test_a10_part_c.py`: `fwd_diff = 0.00e+00`, `bwd_diff = 0.00e+00` across `"split"`, `"legacy_split"`, `"none"`, `"sac_mm"`, `"sac_post"`, `"mlp_only"`; `inference_mode diff = 0.0`; `window-exact micro=2 vs micro=1 dLoss1 = 4.77e-07`; `verify_segment_resume dLoss = 4.77e-07`, `key_diff = False`; `130M`/`300M`/`520M` 100% untouched.
  - `/workspace/tools/test_ddp_train.py` (2-rank DDP): `ShardedInklingMuonH verify_segment_resume` `abs_dloss_resume = 0.0`, `key_diff = False`; `smoke=True` and `smoke=False` (`args.max_steps=None`, `--act_ckpt 1`, `a10_parity_200.json` `step1_abs_dloss = 0.0`, `max_abs_dloss_200 = 0.0`, `parity_ok = True`); `nanotb.score.run(..., causal=True, stateless=True)` `max_diff = 0.0`.
  - `preflight.py`: `files` (`0.13 MiB`), `budget_json`, `budget_stop`, `lint` (`18 .py`), `paths`, `nanotb_api`, `model_import` all PASS.

- **Active Smoke & Pre-Packed Next Tarball (`Rules 3, 5, 7, 9, 10, 14`)**:
  - **Active GPU Job**: `Job 5` (`/workspace/sr59_a10_12b_smoke_v5.tar.gz`, swapped from queued `Job 4` via `withdraw.sh` preserving queue age; `130 KiB`, SHA-256 `5d875b42a54a3054fedd26db220ba8f13226d4c952f9525a396a00c790bc8a65`)
  - **Pre-packed 200-step Parity/Timing Tarball (ready on deck)**: `/workspace/sr59_a10_12b_parity200.tar.gz` (`130 KiB`, SHA-256 `64ad0da628fdfc39cf6cb7d1af43ca3a9356c9f1024ce9212d4403cdf9097406`; symmetric CUDA-synced `run_step` timing across `legacy_split` & clocked candidate, `sr59_ckpt_policy.install(M, inkling_ckpt)` one-line host ladder drop-in, `cpp_cache_precompile_headers = False`, and `zero_grads()` on segment resume)
  - **Branch**: `origin/sr-59/a10-12b-ckpt-policy`

- **Expected Result & Next Step**:
  - Smoke evaluates unified Part A + B + C at `1.2B` (`qk_l2_clip = 16.0`, `gd_g1h128`): `legacy_split` vs `fused_split` (`~3,647 ms/step`) vs `m1_auto_plan` (`sac8_post10`) vs `m1_sac12_post6` vs `m1_mlp_only18` vs `micro=2` (`m2_split18`, `m2_auto_plan`, `m2_sac3_mlp1_sp14`), plus `verify_segment_resume` (`resume_ok = True`).
  - Immediately submit `/workspace/sr59_a10_12b_parity200.tar.gz` once smoke passes, then post full Rule 12 report (`"<change>: x.xx times faster at 1.2B"`, `ms/step` before/after, 200-step `seed=0` parity, HBM curve, `step=20` resume check, and `branch@commit`) to `#aad67c1`.
