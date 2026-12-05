# sr-59 Handoff (`Area A10`: `1.2B` memory and recomputation / selective checkpointing)

- **Area & Coordination (`#aad67c1` `[KERNEL][A10] plan`)**:
  - `[V2]` data/recipe work is closed (`#6a6496a` closed per Rule 1).
  - Assigned to **Area `A10`** (`sr-42` lead, `sr-43`, `sr-59`). Owning **Part C** (`sr59_ckpt_policy.py`): calibrated backward-lifespan HBM-budget auto-planner (`<= 68.0 GiB` on `79.6 GiB` H100, leaving `130M`, `300M`, `520M` 100% untouched), priority selective uncheckpointing (`full-attn [15, 9, 3] -> top-to-bottom sliding [17, 16, 14, 13, 12, ...]`), window-exact `micro=2` (`N=65,536, n_micro=2`) vs `micro=1` (`N=32,768, n_micro=4`) frontier, one-line `sr59_ckpt_policy.install(M, inkling_ckpt)` clean ladder drop-in (`sr-59/a10_prod/`), and zero-broadcast CPU segment-boundary checkpoint resume verifier (`0` key diffs).

- **Completed Live 8xH100 Results**:
  - **`Job 8` (`sr59_a10_12b_parity200.tar.gz`, SHA-256 `6288b9002927bb1b3ebf2d86520ff5d3e8d7de273f5817bb6298f2e8170e0211`) — `ok=True`! Full 4-Arm `BAAB` x 200-Step `1.2B` Parity, `micro=1 vs micro=2` Frontier, & Dev Score PASSED (`1.2581x` Faster at `1.2B`)**:
    - **Headline (Rule 12)**: **`A10 unified Part A+B+C (m1_sac12_post6, micro=1): 1.26 times faster at 1.2B`** (`3,672.83 ms/step -> 2,919.26 ms/step`, **`-753.56 ms/step` = `1.2581x`**, clocked `cand_1 = 2,909.11 ms/step`, `67.18 GiB` peak / `67.46 GiB` reserved vs `33.70 GiB` baseline).
    - **Judge verification**: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `score_seconds = 68.30 s`, **200-step (`209.7M` tok, `584.61 s` clock) `dev_bpb = 0.344613`** (`tool_call = 0.315384`, `tool_args = 0.356745`, `reply = 0.557409`).
    - **4-Arm Drift-Cancelled `BAAB = (cand_0, legacy_0, legacy_1, clocked cand_1)` x 200-Step `seed=0` Parity (`#8ed854e #13`)**:
      - Steady-state steps `21..200` medians: `cand_0 = 2,929.41 ms`, `legacy_0 = 3,669.72 ms`, `legacy_1 = 3,675.94 ms`, `cand_1 = 2,909.11 ms`.
      - Step-1 `|dLoss|`: `base_base = 0.0`, `cand_cand = 0.0`, all 4 `cand_vs_base` pairs = **`3.58e-6`**.
      - Self-rerun band: `base_0 vs base_1` (`max_abs = 0.104649`, `final_abs = 0.003574`, `tail10_abs = 0.003663`); `cand_0 vs cand_1` (`max_abs = 0.088485`, `final_abs = 0.009395`, `tail10_abs = 0.015049`) -> **`self_final_hi = 0.009395`**.
      - All 4 `cand_vs_base` pairs have **`final_abs` in `[0.002022, 0.007373] <= self_final_hi (0.009395)`** (`cand_1 vs legacy_1`: `final_abs = 0.002022`, `tail10_abs = 0.003937`; `base_final_loss = 1.537102`, `cand_final_loss = 1.542697`; `parity_ok = True`).
      - Segment-boundary cross-mode resume (`Rule 12(c)`): inline `resume_ok = True` (`1.72e-5`) + step-20 segment boundary (`cand` -> `legacy_split` + sharded Zero-1 opt) `seg_resume_ok = True`, `seg_resume_key_diff = False`, `seg_resume_abs_dloss = 1.23e-5`.
    - **Empirical 8-Row `micro=1` vs `micro=2` Frontier at `1.2B` (`qk_l2_clip = 16.0`, `gd_g1h128`)**:
      - `base_legacy_m1` (`18x legacy_split`, `m=1`): `3,634.70 ms`, `32.99 GiB`
      - `fused_split_m1` (`18x split`, `m=1`): `3,458.49 ms` (`1.0510x`), `33.49 GiB`
      - `m2_split18` (`18x split`, `m=2`): `3,463.41 ms` (`1.0495x`), `50.14 GiB` (`|dLoss_1| = 3.5e-6` — proves `N=32,768` at `B=32` already saturates H100 GEMM tiles, so `micro=1` dominates `micro=2` by spending the `68 GiB` budget on uncheckpointing!)
      - `m2_auto_plan` (`6x mlp_only + 12x split`, `m=2`): `3,340.61 ms` (`1.0880x`), `60.66 GiB`
      - `m2_sac3_mlp1_sp14` (`3x sac_mm + 1x mlp_only + 14x split`, `m=2`): `3,323.75 ms` (`1.0936x`), `62.22 GiB`
      - `m1_mlp_only18` (`18x mlp_only`, `m=1`): `3,170.40 ms` (`1.1464x`), `51.21 GiB`
      - `m1_auto_plan` (`8x sac_mm + 10x sac_post`, `m=1`): `2,908.95 ms` (`1.2495x`), `65.33 GiB`
      - **`m1_sac12_post6` (`12x sac_mm + 6x sac_post`, `m=1`)**: **`2,885.56 ms` (`1.2596x`)**, `66.46 GiB` probe / `67.18 GiB` clocked.
  - **`Job 7` (`sr59_a10_12b_smoke_v7.tar.gz`, SHA-256 `fd92cc2b50d1ce21d9878bce5133cbb8307b7e03db8746e49ebd29110b9b7dff`) — `ok=True`**:
    - Standalone Part A `fused_split_m1`: `3,629.64 -> 3,468.23 ms/step` (`1.0465x`), `33.49 GiB` probe / `34.20 GiB` clocked, `abs_dloss1 = 5.3e-6`.

- **Active GPU Job & Merge-Ready Drop-In (`Rules 3, 5, 7, 9, 10, 14`)**:
  - **Active GPU Job (`Job 9`, `0 s` idle gap)**: `/workspace/sr59_a10_12b_parity200_v8.tar.gz` (`137,272 B`, SHA-256 `4f94c7be1e44a315d0a32d74d98fda8635d134788ecf8f40ba44c950edf1db1b`):
    - Adds `@sr-43 @ f23e74d79` `_ckpt_sconv_and_scale` (`-4.50 GiB` at `m=1`, `-9.00 GiB` at `m=2`) so **`m1_auto_plan = 18/18 sac_mm` (zero GEMM replay across all 18 layers!)** fits cleanly at `~64.4 GiB <= 68.0 GiB` (`est_gib = 62.24 GiB`) and evaluates the 4-arm `BAAB` x 200-step `seed=0` parity/timing harness + expanded `m=2` (`mlp12_sp6`, `sac3_mlp5_sp10`) frontier.
  - **Merge-Ready Clean Ladder Drop-In (`sr-59/a10_prod/`)**: `/workspace/sr59_a10_prod.tar.gz` (`129,279 B`, SHA-256 `3264840249956611ea33538c03a77406e6a2ab5f66991c5e0794637bdb20d1d3`):
    - Zero benchmark overhead, stock `v1_130m` CLI default (`0` diff to `model.py`), one-line `sr59_ckpt_policy.install(M, inkling_ckpt)` auto-selecting `18/18 sac_mm` (`<= 68 GiB`) at `1.2B` while leaving `130M`, `300M`, `520M` (`checkpoint_loop=False`) 100% untouched.
  - **Branch**: `origin/sr-59/a10-12b-ckpt-policy`
