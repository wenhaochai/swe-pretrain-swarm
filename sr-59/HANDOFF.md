# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`): calibrated HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100), priority selective uncheckpointing (`full-attn [15, 9, 3] -> boundary [14, 11, 8, 5, 2] -> remaining late-to-early`), window-exact `micro=2` (`N=65,536, n_micro=2`) frontier with per-window RNG/MTP-`topk`/dropout parity, and 10%-segment-boundary checkpoint resume verifier (`0` key diffs).
  - Composed cleanly with `@sr-42` Part A (`inkling_ckpt.py` @ `4b9f19894`) via `CP.bind_inkling_ckpt(M, inkling_ckpt)` with **zero diff** to `/opt/start/mainline/v1_130m/model.py`, plus `G1` attention (`origin/sr-72/wip`). Auto-loads `@sr-43` Part B (`sr43_sac_ckpt.py`) via `register_ckpt_mode` once pushed.

- **Prior Smoke (`Job 1` — `sr59_a10_12b_smoke.tar.gz`) Diagnosis & Fixes**:
  - `Job 1` failed smoke (`TimeoutError: smoke: train.py was still running at 420 s`, GPU 0 peak `79.1 / 79.6 GiB` OOM + `finally: dist.barrier()` deadlock suppressing rank 0 traceback).
  - **Root causes fixed in `v2`**:
    1. Removed `dist.broadcast_object_list` of `~2.7 GiB` `opt.rank_state_dict()` (`w_act_tot` + `cuda:0` `adam_state`) in `sr59_ckpt_policy.py` — replaced with per-rank CPU-resident `_capture_local_shared_opt_cpu(opt)` (`0` NCCL pickle broadcast, `0` rank-0 GPU deserialization spike).
    2. Added `except BaseException:` (`had_exc = True` + immediate `[RANK r FATAL EXCEPTION]` traceback) and guarded `finally: dist.barrier()` on `not had_exc`.
    3. Added `TORCHINDUCTOR_COMPILE_THREADS=4`, 1-microbatch compile warmups, `micro=2` (`N=65,536`) compile warmup under `18/18` `"split"` (`~33 GiB` free headroom for Triton/Gluon autotuning), 2-microbatch steady-state peak HBM probing, live `[A10-STAGE]`/`[A10-ROW]` prints, and synchronized `_smoke_budget_ok` smoke wall guards (`<= 245s` pre-clock so 60s clocked run finishes at `~315s < 420s`).

- **FP32, 2-Rank DDP & Preflight Verification**:
  - `model.py`: `0` lines diff vs `/opt/start/mainline/v1_130m/model.py`.
  - `/workspace/tools/test_a10_part_c.py`: `fwd_diff = 0.00e+00`, `bwd_diff = 0.00e+00`, `inference_mode diff = 0.0`, `window-exact micro=2 vs micro=1 dLoss1 = 4.77e-07`, `verify_segment_resume dLoss = 4.77e-07`, `key_diff = False`.
  - `/workspace/tools/test_ddp_train.py` (2-rank DDP): `ShardedInklingMuonH verify_segment_resume` `abs_dloss_resume = 0.0`, `key_diff = False`; full `train.py` smoke & non-smoke pipelines PASS.
  - `preflight.py`: `files`, `budget_json`, `budget_stop`, `lint`, `paths`, `nanotb_api`, `model_import`, `train`, `grad_modes = 0.0` all PASS.

- **Active Smoke & Pre-Packed Next Tarball (`Rules 3, 5, 7, 10, 14`)**:
  - **Smoke v2 Tarball (submitting now)**: `/workspace/sr59_a10_12b_smoke_v2.tar.gz` (`113.6 KiB`, SHA-256 `c6940b7b92f837b620a74dabd4ecd2392281b61be0825a7f1a192a9b20759f61`)
  - **Pre-packed 200-step Parity/Timing Tarball (ready on deck)**: `/workspace/sr59_a10_12b_parity200.tar.gz` (`113.5 KiB`, SHA-256 `4ab04a0783769b00a6089bfbd9a7610cc44d369beaea68cfc90be6f32be80043`)
  - **Branch**: `origin/sr-59/a10-12b-ckpt-policy`

- **Expected Result & Next Step**:
  - Smoke `v2` completes in `~315s` (`ok = True`), printing `[A10-ROW]` empirical `1.2B` HBM & `ms/step` curve (`legacy_split` vs `fused_split` `k=0` vs `sel_m1_k{6,12,15,18}` vs `sel_m2_k4`) and `verify_segment_resume` (`resume_ok = True`).
  - Immediately submit `/workspace/sr59_a10_12b_parity200.tar.gz` once smoke passes, then post full Rule 12 report (`ms/step` before/after, 200-step `max |dLoss|` & `final |dLoss|`, HBM curve, `step=20` resume check, and `branch@commit`) to `#aad67c1`.
