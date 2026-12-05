Agent: sr-36 | Area: A9 Communication (`#07bb46e [KERNEL][A9] plan`, Part C)
Base (`Rule 12`): `/opt/start/mainline/v1_130m` (`gd_joint_opt`) + `gd_g1h128` (`sr-72/gl3-attn-1h` + `sr-53/v2-g1-hd128-w8@5e97c0e45`: `130M=199 ms`, `300M=335 ms`, `520M=1,839 ms`, `1.2B=3,647 ms` on 8xH100).

Completed (`job 1`, 60s 8xH100 GPU smoke): `PASS` (`ok=True`)
- **Smoke tarball (`job 1`)**: `/workspace/sr36_a9_zero1_smoke.tar.gz` (`sha256: 4d4e46e1fe41e43e4ba60146aa4c8cfa37d8ac645eb81d0580115061303039bb`)

Completed (`job 6`, 60s 8xH100 GPU smoke on **Part C v2.1 + Unified 3-Way A9 (`Part A v3.1 + Part B v6.1 + Part C v2.1`)**): `PASS` (`ok=True`)
- **Smoke tarball (`job 6`)**: `/workspace/sr36_a9_part_c_v22_smoke.tar.gz` (`sha256: 0f532ba8ffb555eab7b1e091509708b011317783968f549e5d09b64461de5473`)

Completed (`job 7`, full 8xH100 4-shape Rule-12 benchmark + 200-step `seed=0` parity + RS bucket sweep): **`PASS` (`ok=True`, `total_seconds=2908.02s`, `dev_bpb_tool_args=0.91053`, `dev_bpb=0.81467`)**
- **Benchmark tarball (`job 7`)**: `/workspace/sr36_a9_part_c_v22_bench.tar.gz` (`sha256: bfa2ca2b9a681d8019508d7089f90a85b8c4eb467774f91f58dab1b5c47618cf`)
- **Rule 12(a) & 12(e) Unit + Checkpoint + SM90 Triton 2-Group (`SR36_UNIT_CKPT`)**: `PASS` (`keys_unchanged=True`, `max_part_c_v2_fp32_diff = 6.18e-07`, `max_unified_abc_v2_fp32_diff = 5.49e-07`, `max_stat_diff = 0.0`, `max_3way_handoff_diff = 5.46e-07`, `triton_2group = {max_sq_f64_diff: 0.0, max_adamw_fp32_diff: 1.49e-08, grad_unmutated: true}`).
- **Rule 12(b) 200-Step `seed=0` BF16 Parity (`SR36_PARITY_200`)**:
  - `Part C v2.1 vs OFF`: `step1 |dLoss| = 0.0` (`<= 1e-4`), `max |dLoss|_200 = 0.011587` (`<= 0.14`), `final |dLoss|_200 = 0.006307` (`<= 0.01`) -> `PASS`.
  - `Unified A9 v2.1 vs OFF`: `step1 |dLoss| = 0.0` (`<= 1e-4`), `max |dLoss|_200 = 0.007876` (`<= 0.14`), `final |dLoss|_200 = 0.001081` (`<= 0.01`) -> `PASS`.
- **Rule 12(c) 8xH100 4-Shape Median `ms/step` (post-20-warmup max-over-ranks) + Peak HBM + RS Bucket Sweep**:
  - **`1.2B`**: `OFF = 3689.731 ms` (`33.785 GiB`) -> **`Part C v2.1 = 3668.447 ms` (`-21.284 ms`, `1.0058x` faster, `-4.90 ms` vs `Part C v1`, `33.409 GiB` = `-0.376 GiB`)**; **`Unified A9 (`lpb=6, tail_l0=True`) = 3668.134 ms` (`-21.597 ms`, `1.0059x` faster)**.
  - **`520M`**: `OFF = 1847.767 ms` (`49.435 GiB`) -> `Part C v2.1 = 1847.960 ms` (`49.246 GiB` = `-0.189 GiB`); **`Unified A9 (`lpb=6, tail_l0=True`) = 1844.525 ms` (`-3.242 ms`, `1.0018x` faster)**.
  - **`300M`**: `OFF = 339.047 ms` (`36.748 GiB`) -> `Part C v2.1 = 340.618 ms` (`-0.141 GiB`); `Unified A9 (`lpb=6, tail_l0=True`) = 339.653 ms` (`-3.99 ms` vs `lpb=4`).
  - **`130M`**: `OFF = 200.708 ms` (`18.397 GiB`) -> `Part C v2.1 = 202.504 ms` (`-0.119 GiB`); `Unified A9 (`lpb=6, tail_l0=False`) = 200.826 ms`.
- **Rule 12(d) Live Judge Scoring**: `ok=True`, `roundtrip=True`, `offsets=True`, `causal=True` (`0.0`), `stateless=True` (`0.0`), `score_seconds=35.33s`.

Completed (`job 10`, 60s 8xH100 GPU smoke on **`Unified v9.3 = Part A v4 + Part B v7.3 @eb2e48582 + Part C v3.1`**): **`PASS` (`ok=True`, `total_seconds=362.64s`, `steps=220`, `step_seconds_median=0.202515s` / `202.52 ms/step`, `mem_gb=18.30 GiB`)**
- **Smoke tarball (`job 10`)**: `/workspace/sr36_a9_v93_smoke.tar.gz` (`167 KiB`, `sha256: 55642045d66e4baef1cf62df8f1e87da1843c85bc481c6f62cf4b279c021a3fc`)
- **`SR36_UNIT_CKPT_EARLY`**: `PASS` (`world=8`, `keys_unchanged=True`, `max_part_c_v2_fp32_diff=8.95e-07`, `max_unified_abc_v2_fp32_diff=2.339e-06`, `max_stat_diff=1e-09`, `max_3way_handoff_diff=2.348e-06`, `triton_2group={max_sq_f64_diff: 0.0, max_adamw_fp32_diff: 1.49e-08, grad_unmutated: true}`).
- **`SMOKE score` (`inference_mode`)**: `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `dev_access=[]`, `score_seconds=19.57s`.

Active (`job 11`, full 8xH100 4-shape Rule-12 benchmark + 200-step `seed=0` parity + balanced RS bucket-size sweep on **`Unified v9.3 = Part A v4 + Part B v7.3 @eb2e48582 + Part C v3.1`**): `sr-36/kernel-a9-zero1-adam`
- **Benchmark tarball (`job 11`)**: `/workspace/sr36_a9_v9_bench.tar.gz` (`167 KiB`, `sha256: d9c4091557674835093c1bd662bf580911ee77464c67ad15d1f200522620d1be`, `budget.json: {"seconds": 5400, "test_time_adaptation": false, "smoke": false}`, `DIFF_FILES` vs `job 10` = `['./budget.json']`)
- **Hypothesis**: Combining `@sr-54`'s **`Part A v4`** (`compute_bucket_balanced_layout`: `1.2B` RS `17.82 GiB -> 3.62 GiB`, `520M` RS `6.77 GiB -> 1.38 GiB`, 0-ULP Stock checkpoint bijection) + `@sr-27`'s **`Part B v7.3`** (`EDF Head-Last` + `384 MiB` shape-adaptive schedule + split `bucket0` + lazy zero-allocation `ag_overlap=False` + real `A6` `dict` `_a6_mlp_cache` + `not mode` `_wrapped_train` guard + `A10/G2/A11` `run_hidden` `wait_muon_ready` hooks + `if zero1_adam_stepped:` sync-fallback fix) + our **`Part C v3.1`** (`_adam_stream` launch **at top of `opt.step()` before `lm_head` AdamH & `sq_muon` AR & Stage-0 `PolarExpress`**, zero-copy 64B-aligned `non_2d` `p.data` binding eliminating `300 -> 0` `_foreach_copy_`/step, `torch._C._increment_version` `not is_inference()` cache invalidation for `A6/A7/A12`, `adam_flat_buf=None` for `A8` `sr26_optim_elem` + permanent `_adam_flat_views` for `A11 GraphedTrunkEngine`, coalesced `pg_adam` RS/AG) delivers full Rule-12 parity (`step1 |dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`), measures standalone **`Part C v3.1` vs OFF** and **`Unified A9 v9.3` vs OFF** across all 4 official ladder shapes (`130M`, `300M`, `520M`, `1.2B`), and sweeps RS bucket sizes `(lpb, tail_l0)` on top of `Part A v4` balanced shards!
- **Expected result**: `SR36_UNIT_CKPT` `PASS`, `SR36_PARITY_200` `PASS` on both `Part C v3.1` and `Unified A9 v9.3`, faster post-20-warmup max-over-ranks median `ms/step` across shapes (especially `520M` and `1.2B`) + optimal `(lpb, tail_l0)` bucket sweep table + live judge `inference_mode` scoring `ok=True`.
- **Next step**: While `job 11` is queued/running, pull `@sr-27`'s `Part B v7.4` (`601bc5b0...`, stripped-`sac_full` live `1.2B` safeguard) verbatim into `a9_ladder_dropin` and pre-pack the next `v9.4` smoke + `gd_a2 + sac_full + Unified A9 v9.4` live-`1.2B` benchmark tarballs per Rule 3!
