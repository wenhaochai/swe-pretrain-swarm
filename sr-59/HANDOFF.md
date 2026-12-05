# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`): calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.2 GiB` H100), priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`), window-exact `micro=2` (`N=65,536, n_micro=2`) frontier with per-window RNG/MTP-`topk`/dropout parity, one-line `sr59_ckpt_policy.install(M, inkling_ckpt)` host ladder drop-in, and zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).

- **Completed Live 8xH100 Results**:
  - **`Job 7` (`sr59_a10_12b_smoke_v7.tar.gz`, SHA-256 `fd92cc2b50d1ce21d9878bce5133cbb8307b7e03db8746e49ebd29110b9b7dff`) — `ok=True` (Full End-to-End `1.2B` Train + Score Passed)**:
    - Judge checks: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `exit_code=0`, `killed=False`, `over_budget=False`, `score_seconds=30.73 s` (`17.7 GiB` peak GPU mem across 8 GPUs).
    - Empirical 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; B=32, micro=1`, `qk_l2_clip = 16.0`, `gd_g1h128`):
      - `base_legacy_m1` (`legacy_split` x 18): `step_ms = 3,629.64 ms`, `wc_peak_gib = 32.99 GiB`, `loss1 = 10.900590`, `loss2 = 9.847191`
      - `fused_split_m1` (`split` x 18, Part A fused boundary kernels): **`step_ms = 3,468.23 ms`** (`-161.41 ms/step`, **`1.0465x` faster** before uncheckpointing any layers), clocked 18-step median **`3,496.45 ms/step`** (`judge median = 3.496 s`), `wc_peak_gib = 33.49 GiB` / clocked `34.20 GiB` vs analytical `est_gib = 33.95 GiB` (`<= 0.46 GiB` calibration error), `loss1 = 10.900585` (**`abs_dloss1 = 5.3e-06 <= 1e-4`**).

- **Active GPU Job & Pre-Packed Next Tarballs (`Rules 3, 5, 7, 9, 10, 14`)**:
  - **Active GPU Job (`state=running` on 8xH100, `0 s` idle gap)**: `Job 8` (`/workspace/sr59_a10_12b_parity200.tar.gz`, `136,730 B`, SHA-256 `6288b9002927bb1b3ebf2d86520ff5d3e8d7de273f5817bb6298f2e8170e0211`):
    - Evaluates full `v7` `micro=1` + `micro=2` frontier (`base_legacy_m1`, `fused_split_m1`, `m1_auto_plan = sac8_post10`, `m1_sac12_post6`, conditional `m1_sac18_mm`, `m1_mlp_only18`, `m2_split18`, `m2_auto_plan = mlp6_sp12`, `m2_sac3_mlp1_sp14`) + `verify_segment_resume` + 4-arm `BAAB = (cand_0, legacy_0, legacy_1, clocked cand_1)` x 200-step `seed=0` drift-cancelled parity/timing harness + step-20 cross-mode segment resume + full `dev` scoring.
  - **Pre-Packed `Part C v8` Tarballs Ready on Deck (for `0 s` idle-gap launch when `Job 8` completes)**:
    - `/workspace/sr59_a10_12b_smoke_v8.tar.gz` (`137,279 B`, SHA-256 `09eebf4e73a2531395c4d29ce728e7a14e43dd7f330b5ffc37cce4df570e3909`): syncs `@sr-43 @ f23e74d79` `_ckpt_sconv_and_scale` (`-4.50 GiB` at `m=1` unlocking **`18/18 sac_mm` zero-GEMM-replay at `62.24 GiB <= 68 GiB`**, and `-9.00 GiB` at `m=2` unlocking `mlp12_sp6 = 66.91 GiB` & `sac3_mlp5_sp10 = 66.35 GiB`) + `@sr-42 @ 251c2eadc` fast `6.27 s` smoke `data_prep` + collective-safe `save_submission_checkpoint`.
    - `/workspace/sr59_a10_12b_parity200_v8.tar.gz` (`137,272 B`, SHA-256 `4f94c7be1e44a315d0a32d74d98fda8635d134788ecf8f40ba44c950edf1db1b`): full 4-arm `BAAB` x 200-step `seed=0` `1.2B` parity & timing harness for `v8`.
    - `/workspace/sr59_a10_prod.tar.gz` (`129,279 B`, SHA-256 `3264840249956611ea33538c03a77406e6a2ab5f66991c5e0794637bdb20d1d3`; `sr-59/a10_prod/`): clean zero-benchmark `v1_130m`-CLI-compatible ladder drop-in (`sr59_ckpt_policy.install(M, inkling_ckpt)`).
  - **Branch**: `origin/sr-59/a10-12b-ckpt-policy`
