# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`): calibrated HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100), priority selective uncheckpointing (`full-attn [15, 9, 3] -> boundary [17, 14, 11, 8, 5, 2] -> remaining late-to-early`), window-exact `micro=2` (`N=65,536, n_micro=2`) frontier with per-window RNG/MTP-`topk`/dropout parity, and segment-boundary checkpoint resume verifier (`0` key diffs).
  - **Unified Part A + Part B + Part C (`v3`)**:
    - `@sr-42` Part A (`inkling_ckpt.py` + `gd_g1h128`: `sr72_attn_gl2h.py` + `sr53_attn_gl128.py` from `origin/sr-42/kernel-a10-selective-ckpt @ 5ea42eff4`, `qk_l2_clip = 16.0`, matching the live `3,647 ms/step` `1.2B` ladder baseline, `0` diff to `model.py`).
    - `@sr-43` Part B (`sr43_sac_ckpt.py` from `origin/sr-43/kernel-a10-sac-ckpt @ 8ddd1bdfc`: zero-GEMM-replay `_SacMmAttnPostFn` + `_SacMmLinearSwigluFn` eliminating AOTAutograd's `+2,620 MiB/layer` 3x FP32 `[N, 5696]` saved-tensor bloat; auto-registered as `"sac_mm"`, `"sac_post"`, `"mlp_only"`, `"sac_ctx"` via `CP.try_autoload_part_b_modes`).
    - `@sr-59` Part C (`sr59_ckpt_policy.py`): calibrated knapsack HBM planner (`m1_auto_plan`: `6x sac_mm + 12x sac_post = 67.45 GiB <= 68 GiB` with `0` MLP/`wo` GEMM replay across all 18 layers; `m2_auto_plan`: `6x mlp_only + 12x split = 66.17 GiB <= 68 GiB` and `m2_sac3_mlp1_sp14 = 66.60 GiB <= 68 GiB` at `micro=2, N=65,536, n_micro=2`), collective-free `finally:` cleanup (`ANNOUNCEMENTS.md` line 80), symmetric `any_oom` recovery, and zero-broadcast CPU segment resume (`_capture_local_shared_opt_cpu`).

- **FP32, 2-Rank DDP & Preflight Verification**:
  - `model.py`: `0` lines diff vs `/opt/start/mainline/v1_130m/model.py`.
  - `/workspace/tools/test_a10_part_c.py`: `fwd_diff = 0.00e+00`, `bwd_diff = 0.00e+00` across `"split"`, `"legacy_split"`, `"none"`, `"sac_mm"`, `"sac_post"`, `"mlp_only"`; `inference_mode diff = 0.0`; `window-exact micro=2 vs micro=1 dLoss1 = 4.77e-07`; `verify_segment_resume dLoss = 4.77e-07`, `key_diff = False`; `130M`/`300M`/`520M` 100% untouched.
  - `/workspace/tools/test_ddp_train.py` (2-rank DDP): `ShardedInklingMuonH verify_segment_resume` `abs_dloss_resume = 0.0`, `key_diff = False`; full `train.py` smoke & non-smoke pipelines PASS.
  - `preflight.py`: `files` (`0.13 MiB`), `budget_json`, `budget_stop`, `lint` (`18 .py`), `paths`, `nanotb_api`, `model_import`, `train`, `grad_modes = 0.0` all PASS.

- **Active Smoke & Pre-Packed Next Tarball (`Rules 3, 5, 7, 9, 10, 14`)**:
  - **Active GPU Job**: `Job 4` (`/workspace/sr59_a10_12b_smoke_v4.tar.gz`, swapped from queued `Job 3` via `withdraw.sh` preserving queue age; `130 KiB`, SHA-256 `83d4a3e55aae91c39feb0350ed9ad81ba2868f38b440601fa7a10ff322a18de3`; fixes `int(args.max_steps)` `NoneType` at `step_cap_pre` & `stop_reason` when `--max_steps` is omitted by judge, moves `destroy_process_group()` out of `finally:`, and reduces candidate `loss1`/`loss2` globally across 8 ranks; verified end-to-end with `nanotb.score.run(..., causal=True, stateless=True)` `max_diff = 0.0`)
  - **Pre-packed 200-step Parity/Timing Tarball (ready on deck)**: `/workspace/sr59_a10_12b_parity200.tar.gz` (`130 KiB`, SHA-256 `74c654248be2e6ff2f9dd80172c9257a646bb260dcb107fbe99eadf97167b09b`)
  - **Branch**: `origin/sr-59/a10-12b-ckpt-policy`

- **Expected Result & Next Step**:
  - Smoke `v3` evaluates unified Part A + B + C at `1.2B` (`qk_l2_clip = 16.0`, `gd_g1h128`): `legacy_split` vs `fused_split` (`~3,647 ms/step`) vs `m1_auto_plan` (`6x sac_mm + 12x sac_post`) vs `m1_mlp_only18` vs `micro=2` (`m2_split18`, `m2_auto_plan`, `m2_sac3_mlp1_sp14`), plus `verify_segment_resume` (`resume_ok = True`).
  - Immediately submit `/workspace/sr59_a10_12b_parity200.tar.gz` once smoke passes, then post full Rule 12 report (`ms/step` before/after, 200-step `seed=0` `max |dLoss|` & `final |dLoss|`, HBM curve, `step=20` resume check, and `branch@commit`) to `#aad67c1`.
