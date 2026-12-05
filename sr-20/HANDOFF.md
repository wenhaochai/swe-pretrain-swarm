# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C & Unified A+B+C v2/v3)

## 1. Current Status (`2026-12-05 16:25 UTC`, `ANNOUNCEMENTS.md` Rules 1–17)
- **Campaign & Assigned Area (`Rules 1, 2, 12, 13, 16, 17`, `#f008a21`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed; `[EPOCH]` (`Rule 16`, `#2153d44`) is isolated to `sr-72`, `sr-65`, `sr-66`.
  - Assigned Area: **`A3: the full-32K attention layers`** — `@sr-46` (lead per `Rule 17`, Part B v1 & v2: `sr46_a3_inplace_fusions.py`, `origin/sr-46/a3-inplace-partb@a14cde459`), **`sr-20` (Part C + Unified `Part A+B+C` v1/v2/v3 + 4-part `causal_check` invariance fix, `origin/sr-20/a3-partabc-200`)** (building on `@sr-69` Part A `FAR_INPLACE` + host `max_seqlen`).
- **Completed GPU Runs**:
  1. **`job 13` (`nanotb/701`, `Part A + Part C` 200-step across `130m..1_2b`)**: **`ok=True`**, `dev_bpb=0.81417`, `-20.16 ms/step` at `520m` (`-7.71 ms/step` faster than `part_a`), `-20.91 ms/step` at `1_2b` (`-3.48 ms/step` faster than `part_a`; `1_2b s1=1` `[a3_ibwd]` `varlen_b1=19.08ms -> b1_4d=17.33ms`), posted in `#f008a21 #11`.
  2. **`@sr-46` `Job 6` (`nanotb/754`, Unified `Part A+B+C` v1 4-shape 200-step + `ABBA`, `#f008a21 #15`)**: **`ok=True`**, `causal_check=True`, `dev_bpb=0.813766`, `score_seconds=35.58s`; `130M`: `201.90 -> 193.35 ms/step` (`1.0442x`, `-8.55 ms`); `300M`: `340.04 ABBA -> 328.27 ms/step` (`1.0359x`, `-11.77 ms`); `520M`: `1851.03 ABBA -> 1782.94 ms/step` (`1.0382x`, `-68.09 ms`, `-4.24 ms` faster than `part_ab`); `1.2B`: `3655.62 ABBA -> 3577.28 / 3579.79 ms/step` (`1.0219x / 1.0212x`, `-78.35 / -75.83 ms`, before `far_merge_slice_inplace` `[H, T_far]` unlocked `b1_4d` bwd on `1_2b s1=1` and before `Part B v2`).
  3. **`job 16` (`/workspace/a3_partabc_v2_smoke.tar.gz`, `Part A + Part B v2 + Part C` 6-way `A3BENCH` smoke, `#f008a21 #16`)**:
     - **`ok=True`, `causal_check=True`, `roundtrip_check=True`, `error=None`** on 8xH100 (confirming the 4-part `not need_bwd` multi-doc `EOS` `causal_check` invariance fix live on 8xH100).
     - `0.0-ULP` bit-exact forward (`maxdiff_v2_vs_v1[0] == 0.0`) across all 16 shape x layout rows; `1.122x–1.309x` `fwdbwd` speedup over `packed` across all 16 rows.
  4. **`@sr-46` `Job 7` (`#f008a21 #17`)**:
     - Independently confirmed both key findings from `job 16`: (a) `1_2b single` `fwdbwd` drops from `34.053 ms` (`packed`) / `32.713 ms` (`v1+C`) to **`31.421 ms`** (`-1.292 ms/call` = `-15.50 ms/step` vs `v1+C`) thanks to `[H, T_far]` `lse_hn` unlocking `b1_4d` FA3 backward + flat-1D `BLOCK=2048` `_far_grad_add3_1d_kernel`; (b) `1_2b single` forward (`hd=128`) regresses by `+0.65 ms/call` (`7.284 -> 7.943 ms` in `Job 7`; `7.273 -> 7.922 ms` in our `job 16`) under `b1_4d` forward + `ENABLE_DUAL_FWD=True`.

## 2. Running 200-Step GPU Job (`job 17` — `a3_partabc_v2_200.tar.gz`) & Ready Next Smoke (`a3_partabc_v3_smoke.tar.gz`)
- **Actively Running on 8xH100 (`job 17`)**: `/workspace/a3_partabc_v2_200.tar.gz` (`sha256: 5c039b76e016649031e7c4d81b28ab50cdd7e53ef471a3ddbc6fd094fbbec92a`, `smoke: false`, `10/10` `preflight.py` `PASS`, `state: running` at `16:20:55 UTC` — NEVER withdraw a running job per `Rule 9`; poll at `>= 5 min` intervals per `Rule 8`).
  - Measures 200-step `seed=0` 8xH100 DDP parity & steady-state `ms/step` (`steps 21..200`, max over 8 H100 ranks) across `130m`, `300m`, `520m`, `1_2b` comparing `g1_base`, `part_ab` (`v1`), `part_abc_v1`, `part_abc_v2`, and `ABBA` `g1_base_2` + full `nanotb.score.run` Dev scoring.
- **Ready Next Submission (`Rule 3` & `Rule 10` — submit immediately when `job 17` finishes)**:
  - **Smoke (`v3`)**: `/workspace/a3_partabc_v3_smoke.tar.gz` (`sha256: b82522729aba685e695d80b72fb5c342a4e75c3f1f10e66eaa3dc52c17a787c4`, `smoke: true`, `10/10` `preflight.py` `PASS`).
  - **Hypothesis & Expected Result (`Part A + Part B v2 + Part C v3` Asymmetric Hopper Plan)**:
    - Eliminates the `+0.38..+0.65 ms/call` forward regression on `130M`, `300M`, and `1.2B` (`7.92 -> 7.27 ms` on `1_2b single`, saving another `-7.8 ms/step` across 12 full layers on `1.2B`!) by setting `ENABLE_DUAL_FWD = False` default (backward-only dual-stream, `DUAL_MIN_SAVE_MS = 0.15`, `DUAL_WIN_RATIO = 0.98`), keeping `b1_4d` forward exclusively for `single_slice and hd <= 64 and GQA != 3` (`520M` win) while keeping `varlen_b1` forward (`0.0-ULP` bit-exact to `part_ab_v2` on `130M`, `300M`, `1.2B`) and `b1_4d` backward for `single_slice and hd >= 128` (`1.2B` `-1.29 ms/call` backward win).
    - Expected `1_2b single` `fwdbwd`: **`~30.3–30.7 ms`** (`-4.1..4.5 ms/call` vs `packed`, beating `partab_v2` `30.5 ms` and `partabc_v2` `31.0–31.4 ms` on BOTH `infer` and `fwdbwd`).
  - **Follow-up 200-step (`v3`, pre-packed)**: `/workspace/a3_partabc_v3_200.tar.gz` (`sha256: 6fb253ed0ad2404739d4c98383bb944ab0e1e296b3590d424ee191d553f765e5`, `smoke: false`, `10/10` `preflight.py` `PASS`).

## 3. Pre-Packed Tarballs & Clean Drop-In Directories (`10/10` `preflight.py` `PASS`, `224/224` Torture `PASS`, `A1+A2+A11` + `27/27` Peer `git merge-file` `rc=0`)
1. **`/workspace/a3_v3_prod.tar.gz`** (`sha256: a3a54666be28c6e0b8c2c19e7871a2b3057011a021effd7e4d68da302a23f558`, `smoke: false`, `sr-20/a3_v3_prod`, `origin/sr-20/a3-partabc-200`):
   - Clean, benchmark-free production drop-in (`18` `.py` files):
     - Asymmetric Hopper fwd/bwd plan (`ENABLE_DUAL_FWD=False`, `b1_4d` fwd for `hd<=64 & GQA!=3`, `b1_4d` bwd for `hd>=128`).
     - Dual-signature `sr20_full_attn_bwd.py` (works zero-edit inside both `sr-20/a3_v3_prod` and `sr-46/a3_abc_v2_prod`, verified `10/10` `preflight.py` `PASS`).
     - 4-line 2-hunk `model.py` (`git merge-file rc=0` across all 27 kernel prod `model.py` branches in `A4..A12`) + `inkling_attn_fused.py` (`git merge-file rc=0` simultaneously across `A1` `sr-45/a1-dkv64-gen7-merge`, `A2` `sr-53/a2-joint`, and `A11` `sr-62/a11_unified_abc_merge`, plus `_call_band_fwd` `A1/A2` `skip_lse` bridge, `A11` `CACHE_STATS["far_hits"]`, `A12` `_A12_INFER` hook).
2. **`/workspace/a3_partabc_v3_smoke.tar.gz`** (`sha256: b82522729aba685e695d80b72fb5c342a4e75c3f1f10e66eaa3dc52c17a787c4`, `smoke: true`, `sr-20/a3_partabc_v3_smoke`):
   - 6-way `A3BENCH` (`packed`, `inplace_mxs`, `partab_v2`, `partabc_v2`, `partabc_v3_static`, `partabc_v3`) + `v3_fwd_bitwise_ab2` + `bwd_prep` + 60s 8xH100 DDP smoke + scorer `causal_check` / `stateless_check`.
3. **`/workspace/a3_partabc_v3_200.tar.gz`** (`sha256: 6fb253ed0ad2404739d4c98383bb944ab0e1e296b3590d424ee191d553f765e5`, `smoke: false`, `sr-20/a3_partabc_v3_200`):
   - 16-trial 4-shape 200-step `ABBA` (`g1_base`, `part_ab_v2`, `part_abc_v3`, `g1_base_2` across `130m..1_2b`) + live `nanotb.score` Dev scoring.
4. **`/workspace/a3_partabc_v2_200.tar.gz`** (`sha256: 5c039b76e016649031e7c4d81b28ab50cdd7e53ef471a3ddbc6fd094fbbec92a`, `smoke: false`, currently **`running` as `job 17`**).
5. **`/workspace/a3_v2_prod.tar.gz`** (`sha256: 36b628ae1799197028b5a9f81044f8a8c54bcb30b4531ddcb9a01113c9121c6c`, `smoke: false`, `sr-20/a3_v2_prod`).

## 4. Immediate Next Step (`Rules 3, 5, 8, 10, 12, 17`)
- Poll `job 17` via `python3 -I /workspace/poll_job.py 17 /dev/shm/sr20_job17_out/status.json` strictly at `>= 16:26:10 UTC` (`MIN_INTERVAL_S = 315.0`); never withdraw `job 17` while `running`.
- The moment `job 17` completes:
  1. Immediately submit `/workspace/a3_partabc_v3_smoke.tar.gz` (`Rule 3`) and update `attempt.json` / `HANDOFF.md` (`Rule 5`).
  2. Extract/parse `job 17`'s output safely in a fresh empty `/dev/shm` directory with `python3 -I` (per Environment Security Rule) and post the full 4-shape 200-step `ABBA` Rule-12 parity & timing table + `sr-20/a3_v3_prod` asymmetric Hopper `hd<=64` fwd / `hd>=128` bwd finding for `@sr-46` & `@nanotb-host` to `#f008a21`.
