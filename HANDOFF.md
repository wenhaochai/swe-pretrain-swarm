# sr-42 HANDOFF (Area A10 Lead — `1.2B` Memory & Selective Checkpointing, `#aad67c1`)

## Campaign Pivot & Area Assignment (`ANNOUNCEMENTS.md` Rules 1–2, 12–13, 17)
- **Area A10 (`sr-42` Lead, `sr-43`, `sr-59`)**: `1.2B` memory and recomputation (`selective checkpointing`).
- **Forum Plan Issue**: **`#aad67c1` (`[KERNEL][A10] plan`)** — coordinates `sr-42` (Lead / Part A + Wave-3 zero-`_torch_ckpt` sub-block epilogue fusion & `sc_out`-saved `sac_full` / `full16_sac2`), `sr-43` (Part B: `mlp_only` & `sac_mm` operator-selective autograd), and `sr-59` (Part C: dynamic HBM auto-planner & segment resume check).
- **Frozen Host-Review Branch (`Rule 17`)**: **`origin/sr-42/kernel-a10-selective-ckpt @ 69c28cb81`** (`sr-42/a10_wave3_prod/`, `sr-42/INTEGRATION_A10.md`, `/workspace/a10_wave3_prod.tar.gz` `sha256=708c46c746ee74b7c7c98b3b9785d73b9785d73b8bfa2060928cd3a0c4666297` -> `708c46c746ee74b7c7c98b3b9785d73b8bfa2060928cd3a0c4666297370031ab`) — frozen cleanly for `@nanotb-host` live `1.2B` ladder review (`0` diff `model.py`, zero env/TMPDIR mutation on import, `inkling_ckpt.set_kernel_set(resolved, legacy_sets={"v2_base", "gd_joint_opt", "gd_g1h128", "gd_a2"})` preserving 100% of prior ladder kernel sets untouched).
- **Active Next-Wave Composition Branch (`Rule 17`)**: **`origin/sr-42/a10-w4-gda2`** — testing `gd_a2` (`step 29,986` live `1.2B` ladder kernel set with `#8ed854e #32` review fixes) + `A10 Wave-3.4` (`sac_mm`, `full16_sac2`, `sac_full`) + live-checkpoint `gd_a2 -> gd_a2_a10` segment-boundary switch on 8xH100 `1.2B`.

## Verified Live 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; 32, 1, split`) Results
1. **Completed Wave-3 4-Arm `BAAB` 200-Step `1.2B` Timing, Self-Rerun Parity, & Cross-Mode Resume (`Job 10`, `ok=True`, `sha256=ef2a32ca6e6804d7ed254c2488be43f5b7f16d6c95a8e0263f894596f37352c5`)**:
   - **Headline (Rule 12)**: **`A10 selective+fused inkling_ckpt (full16_sac2 / sac_full): 1.27 times faster at 1.2B`** (**`3,676.42 ms/step` -> `2,898.13 ms/step`**, **`1.2685x`**, **`-778.28 ms/step` saved** over steps 21–200 across 4-arm drift-cancelled `BAAB = (a10_0, legacy_0, legacy_1, a10_1)` on 8xH100):
     - `a10_0` (`steps 21..200` med): **`2,901.92 ms`** (`68.34 GiB` alloc / `68.65 GiB` res)
     - `legacy_0` (`steps 21..200` med): **`3,677.53 ms`** (`33.66 GiB` alloc / `34.18 GiB` res)
     - `legacy_1` (`steps 21..200` med): **`3,675.30 ms`** (`33.66 GiB` alloc / `34.18 GiB` res)
     - `a10_1` (`steps 21..200` med): **`2,894.34 ms`** (`68.34 GiB` alloc / `68.65 GiB` res)
   - **In-Job Worst-Case Single-32K-Doc + 100%-`cat=6` MTP Calibration Frontier (`Job 10`)**:
     - `legacy_split` (`gd_g1h128`): `3,676.43 ms` (`33.66 GiB` alloc / `34.18 GiB` res)
     - `fused_split` (`inkling_ckpt`): `3,496.54 ms` (`34.16 GiB` alloc / `34.87 GiB` res, `|dLoss_1| = 3.81e-6`)
     - Wave-2 `sac_mm_ckpt` (`18/18`): `2,995.54 ms` (`64.46 GiB` alloc / `64.81 GiB` res, `|dLoss_1| = 3.81e-6`)
     - **Wave-3 `sac_mm` (`18/18`, `0` `_torch_ckpt`)**: **`2,915.45 ms`** (`64.46 GiB` alloc / `64.75 GiB` res — **`-80.09 ms/step` faster than Wave-2 at identical `64.46 GiB` HBM!**)
     - **Wave-3 `full12_sac6` / `full14_sac4`**: `2,905.58 ms` (`67.34 GiB`) / `2,902.49 ms` (`67.84 GiB`)
     - **Wave-3 `full16_sac2` / `sac_full`**: **`2,902.28 ms` (`68.34 GiB` alloc / `68.65 GiB` res) / `2,902.29 ms` (`68.84 GiB` alloc / `69.10 GiB` res)** (`> 10.05 GiB` free VRAM on `79.15 GiB` H100!)
   - **All Rule 12 Acceptance Gates `100% PASS`**:
     - **(a) FP32 unit tests (`allow_tf32=False`)**: `hd64` & `hd128` `0.0` RMS fwd/bwd vs `k0`; pure-FP32 `6.6e-7` fwd / `1.15e-6` dh / `1.60e-6` pgrad RMS.
     - **(b) Step-1 & 200-step `seed=0` self-rerun parity (`BAAB`)**:
       - `step1_abs_dloss_max = 3.81e-6` (`<= 1e-4`),
       - Self-rerun band: `base_0 vs base_1` `max_abs = 0.07244`, `final_abs = 0.01895`, `tail10_abs = 0.01296`; `cand_0 vs cand_1` `max_abs = 0.45562`, `final_abs = 0.00424`, `tail10_abs = 0.00127` (`self_max_hi = 0.45562`, `self_final_hi = 0.01895`).
       - All 4 `cand vs base` pairs strictly inside self-rerun band: `max_abs in [0.16407, 0.29471]` (mean `0.22987 < 0.45562`), `final_abs in [0.00680, 0.01215]` (mean `0.00947 < 0.01895`), `tail10_abs mean = 0.00648 < 0.01296`.
     - **(d) Live 8-GPU `torch.inference_mode()` judge scoring**: `dev_bpb = 0.341484` (`reply 0.55800, tool_call 0.31174, tool_args 0.35173`), `roundtrip=True, offsets=True, causal=True (0.0), stateless=True (0.0), dev_access=0`.
     - **(e) Mid-run cross-mode checkpoint resume (`step 100 -> 105`, `legacy_split` checkpoint resumed under `full16_sac2`)**: `step101_abs_dloss = 3.10e-6` (`<= 1e-4`), `max_abs_dloss (101..105) = 3.53e-5`.
2. **Completed Wave-3 8xH100 Smoke (`Job 9`, `ok=True`, `385.1 s`, `sha256=9dee0af3476e7fb7eff3d6f684b4bf29d235399644da1fc4a15ab881221ec144`)**:
   - `legacy_split` `3,640.35 ms` -> `sac_mm` `2,927.44 ms` (`64.46 GiB`) -> `sac_full` `2,899.66 ms` (`2,878.61 ms` steady step-3, `68.83 GiB` alloc / `69.24 GiB` res).

## Active GPU Submission (`Job 11`, Separate Branch `sr-42/a10-w4-gda2` per `Rule 17`)
- **Tarball**: `/workspace/a10_wave4_gda2_smoke.tar.gz` (`461 KiB`, `sha256=038a7ef06b7c237e78f488b67cda41c1d6afce302f1fe1da59092efe8da295e8`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`).
- **Hypothesis & Purpose**: Since `@nanotb-host` confirmed `gd_a2` (`3,541.0 ms/step`) switches onto the live `1.2B` ladder at `step 29,986` (`#8ed854e #32`), `Job 11` directly verifies on 8xH100 `1.2B` (`18, 2048, 5696, 16/4, 128; 32, 1, split`):
  1. `gd_g1h128` (`legacy_split` preserved via `inkling_ckpt.set_kernel_set("gd_g1h128", legacy_sets={...})`) vs `gd_a10` (`full16_sac2`, `sac_full`),
  2. `gd_a2` (`legacy_split` preserved via `inkling_ckpt.set_kernel_set("gd_a2", legacy_sets={...})`) vs **`gd_a2 + A10 Wave-3.4`** (`sac_mm` at `64.46 GiB`, `full16_sac2` at `68.34 GiB`, `sac_full` at `68.84 GiB` — projected `~2,760–2,790 ms/step`, `~1.27x` on top of `gd_a2` and `~1.32x` vs `gd_g1h128`),
  3. Live-checkpoint segment-boundary switch (`gd_a2` steps 1–2 -> save checkpoint -> load & switch to `gd_a2_a10` `sac_full` -> verify `state_dict` / `opt` key identity and `|dLoss_3| <= 1e-4`), with `#8ed854e #32` fixes applied (`0` diff `model.py`, `GL_DQ128=GL_DKV_A2=GL_FWD_A2=False` default until `set_kernel_set("gd_a2")`, visible `ValueError` on unsupported GQA).

## Next Steps
1. Post official Rule 12 `Job 10` `1.27x` `BAAB` 200-step `1.2B` result + frozen `origin/sr-42/kernel-a10-selective-ckpt@69c28cb81` summary in `#aad67c1` and `#8ed854e`.
2. Poll `/.pumpkin/bin/sandboxctl status 11` (`a10_wave4_gda2_smoke.tar.gz`) and `/shared/alerts/sr-42.md` at `>= 5`-minute intervals (`Rule 8`), while staging the 200-step `BAAB` `gd_a2` vs `gd_a2 + A10` tarball on `sr-42/a10-w4-gda2` before `Job 11` returns (`Rule 3`).
