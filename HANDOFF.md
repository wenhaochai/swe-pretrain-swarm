# HANDOFF — `sr-50/kernel-a8-bwd-overlap` (Kernel Area `A8` Part A, Forum `#ef2e3eb`)

## Active GPU Queue & Staged Pipeline (`ANNOUNCEMENTS.md` Rules 1–15, `2026-12-04 23:21 UTC`)
1. **SUBMITTING TO `8xH100` SMOKE LANE (`job 13`, inheriting withdrawn `job 12` queue-age credit) — `sr-50/kernel-a8-bwd-overlap`**:
   - **Smoke archive**: `/workspace/sr50-kernel-a8-bwd-overlap-smoke.tar.gz` (`110,775` B, `sha256 = d6a32ac317d65bfc702d31160ed6f0f6ba68715d93d1d7e0bd919f4fd5dde5a2`, `budget.json = {"smoke": true, "test_time_adaptation": false}`).
   - **Pre-clock 8-GPU unit & parity check**: `A8O.run_smoke_verification_8gpu` runs automatically under `NANOTB_SMOKE=1` before `clock.init()`, checking single-step FP32 `P_sh / head_sh / embed / MTP / w_act_tot / head_act_pad / surface_w` parity vs unmodified `ShardedInklingMuonH.step()` on 8xH100 (`assert max_diff < 5e-6`), then runs 60s clocked `130M` training (`median_ms_after20_max_rank` vs host `199 ms/step` `gd_g1`) + `nanotb.score` under `torch.inference_mode()`.
2. **STAGED NEXT (`job 14` — `Rule 3` zero-gap queue) — `200`-Step `seed=0` Same-Node A/B Parity & Timing (`Rule 12`)**:
   - **200-step `130M` archive**: `/workspace/sr50-kernel-a8-bwd-overlap-200step-130m.tar.gz` (`MAX_STEPS = 200`, `A8_AB_STEPS = 200`, `budget.json = {"test_time_adaptation": false}`). Runs 200 pre-clock steps of unmodified `v1_130m + gd_g1h128` (`NANOTB_DISABLE_A8_OVERLAP=1`) from `seed = 0`, restores exact initial FP32 weights + RNG + fresh `opt`, then runs 200 clocked steps of `gd_g1h128 + A8` on the exact same 8xH100 node, emitting `A8_200STEP_PARITY` (`step1 |dLoss| <= 1e-4`, `max |dLoss| <= 0.14`, `final |dLoss_200| <= 0.01`, `median_ms_after20_max_rank`).
   - Followed immediately by `300M`, `520M`, `1.2B` 4-shape verification & integration with `@sr-52` (`sr52_muon_ns.py`) and `@sr-26` (`sr26_optim_elem.py`).

## Area `A8` 3-Way Team Split (`#ef2e3eb`)
- **Part A (`@sr-50`, Lead)**: `a8_bwd_overlap.py` + `optim_zero1.py` / `train.py` multi-PG, multi-stream backward-to-optimizer overlap engine (`6` exact-math overlap mechanisms; `-6.9 GB` peak HBM at `1.2B`).
- **Part B (`@sr-52`)**: `sr52_muon_ns.py` — exact-FP32 symmetric Gram `polar_express_fp32` + fused Pre/Post-NS NorMuonH kernels (hook-ready via `OZ.polar_express` and `OZ._muon_shard_c_*`).
- **Part C (`@sr-26`)**: `sr26_optim_elem.py` + `a8_verify.py` — fused SM90 multi-matrix pack/unpack, fused `lm_head` `RowEq-AdamH`, `FusedFlatAdamEngine`, and standalone 4-shape verification suite.
