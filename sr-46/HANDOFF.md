# sr-46 Kernel Area A3 (`the full-32K attention layers`, Area Lead per Rule 17 — Part B v1/v2 + Unified Part A+B+C) Handoff

## 1. Completed GPU Runs (`ok=True`)
### A. `Job 7` — `Part B v2` + Multi-Doc `EOS` `causal_check` 8xH100 Smoke (`sr46_a3_pbf_v2_smoke.tar.gz`, `9ef8e2ea...`, `sr-46/a3-inplace-partb@ef05aa445`)
- **Judge (`ok=True`, `error=None`, `killed=False`, `exit 0`)**: `SMOKE score: 8 train window(s), 153518 tokens, 21.99 s; roundtrip True, offsets True, causal True, stateless True; peak GPU memory max 12.4 of 79.6 GiB`; `140` clocked `130M` training steps in `29.97 s` (`median step = 195 ms`, `peak GPU memory max = 20.9 GiB`), `total_seconds = 405.88 s`.
- **8xH100 `A3BENCH` (`packed -> inplace -> pb1c_mxs -> pb2c_mxs` + Sliding-1024 `base -> pb1 -> pb2`)**:
  - `130m`: `single` `19.866 -> 19.061 ms` (`1.042x`, `1.285x` inf), `multi` `12.158 -> 10.987 ms` (`1.107x`, `1.391x` inf); Sliding-1024: `5.119 -> 4.673 -> 4.660 ms` (`1.098x`) & `4.901 -> 4.473 -> 4.426 ms` (`1.107x`).
  - `300m`: `single` `29.978 -> 27.869 -> 27.577 ms` (**`1.087x`, `1.245x` inf, `-0.292 ms` faster than `v1+C`**), `multi` `18.186 -> 16.475 ms` (`1.104x`, `1.300x` inf); Sliding-1024: `7.387 -> 6.776 -> 6.766 ms` (`1.092x`) & `7.052 -> 6.443 -> 6.434 ms` (`1.096x`).
  - `520m`: `single` `19.650 -> 18.672 ms` (`1.052x`, `1.189x` inf), `multi` `12.061 -> 10.859 -> 10.776 ms` (**`1.119x`, `1.361x` inf, `-0.083 ms` faster than `v1+C`**); Sliding-1024: `5.151 -> 4.722 -> 4.718 ms` (`1.092x`) & `4.916 -> 4.447 -> 4.440 ms` (`1.107x`).
  - **`1_2b`**: `single` `34.053 -> 32.713 ->` **`31.421 ms`** (**`1.084x`, `1.238x` inf, `-1.292 ms/call = -15.50 ms/step` faster than `v1+C`**, unlocked by `far_merge_slice_inplace` `[H, T_far]` -> `b1_4d` bwd + 1D `BLOCK=2048` `_far_grad_add3_1d_kernel`), `multi` `20.091 -> 17.544 ms` (`1.145x`, `1.275x` inf); Sliding-1024: `8.303 -> 7.539 -> 7.530 ms` (`1.103x`) & `7.883 -> 7.074 -> 7.065 ms` (`1.116x`).
  - Forward `out` (`[0]`), `dr` (`[4]`), `dsinks` (`[6]`), and `sliding_v2_vs_v1_dsinks_bitwise` are `0.0-ULP` bit-exact (`True`) on `8/8` rows.

### B. `Job 6` (`nanotb/754`) — All-4-Shape 200-Step Unified `Part A + Part B + Part C` Timing & Parity (`sr46_a3_abc_unified_200.tar.gz`, `fc87e1f5...`, `sr-46/a3-inplace-partb@5df1c2be2`)
- **Judge (`ok=True`)**: `error=None`, `killed=False`, `dev_access=0`, `roundtrip=True`, `causal_check=True`, `stateless_check=True`, `score_seconds=35.58s`, `dev_bpb=0.813766`, `dev_bpb_tool_args=0.909608`, `total_seconds=5492.32s`.
- **Steady-State 200-Step (`steps 21..200`, `seed=0`, max over 8 H100 ranks) `med_ms` & `ABBA` Parity (`g1_base` -> `part_ab` -> `part_abc`, `qk_l2_clip=16.0` on `300M..1.2B`)**:
  - **`130M` (`N=65536`)**: `201.896 ms` -> `193.579 ms` (`1.0430x`, `-8.317 ms/step`) -> **`193.346 ms/step`** (**`1.0442x` / `-8.550 ms/step` vs `g1_base`**, `-0.233 ms/step` vs `part_ab`; `mem=18.47 GiB`; `abc_vs_ab`: `dloss_step1=0.0`, `dloss_max=0.01345`, `dloss_final=0.00205` — **`PASS`**).
  - **`300M` (`N=65536`, `abba_base=340.040 ms`, `base_self_max=0.05252`)**: `340.170 ms` (`g1_base_2=339.910 ms`) -> **`part_ab = 328.402 ms/step`** (**`1.0354x` / `-11.638 ms/step` vs `abba_base`**, `mem=36.72 GiB`, `dloss_step1=1.14e-5`, `dloss_max=0.01397`, `dloss_final=0.00586` — **`PASS` + `within_self_rerun_band=True`**) -> **`part_abc = 328.270 ms/step`** (**`1.0359x` / `-11.770 ms/step` vs `abba_base`**, `mem=36.88 GiB`, `dloss_step1=1.14e-5`, `dloss_final=0.04112`).
  - **`520M` (`N=32768`, `abba_base=1851.031 ms`, `base_self_max=0.11543`)**: `1851.886 ms` (`g1_base_2=1850.175 ms`) -> `1787.183 ms` (`-63.848 ms/step`) -> **`part_abc = 1782.944 ms/step`** (**`1.0382x` / `-68.086 ms/step` vs `abba_base`**, **`-4.239 ms/step` faster than `part_ab`**, `mem=49.48 GiB`, `abc_vs_g1`: `dloss_step1=7.63e-6`, `dloss_max=0.03823`, `dloss_final=0.00141` — **`PASS` + `within_self_rerun_band=True`**).
  - **`1.2B` (`N=32768`, `HD=128`, `abba_base=3655.622 ms`, `base_self_max=0.28042`)**: `3657.361 ms` (`g1_base_2=3653.883 ms`) -> **`part_ab = 3577.275 ms/step`** (**`1.0219x` / `-78.347 ms/step` vs `abba_base`**, `mem=33.66 GiB`, `dloss_max=0.02874`, `dloss_final=0.00386` — **`PASS`**) -> **`part_abc = 3579.788 ms/step`** (**`1.0212x` / `-75.834 ms/step` vs `abba_base`**, `mem=33.85 GiB`, `abc_vs_g1`: `dloss_step1=5.72e-6`, `dloss_max=0.04643`, `dloss_final=0.00789` — **`PASS` + `within_self_rerun_band=True`**).

### C. Earlier Smoke & 200-Step Runs (`Jobs 3, 4, 5`)
- `Job 5` (`sr46_a3_abc_unified_smoke.tar.gz`, `0d34af2e...`): `ok=True`, `causal_check=True`, `130M` `193.40 ms/step`.
- `Job 4` (`sr46_a3_partb_all4_200.tar.gz`, `6ab78323...`): `ok=True`, all-4-shape `g1_base -> part_a -> part_ab`.
- `Job 3` (`sr46_a3_inplace_partb_smoke.tar.gz`, `cb317cdb...`): `ok=True`, `193.8 ms/step`.

## 2. Active GPU Submission — `Job 8` (`sr46_a3_pbf_v2_200`, All-4-Shape 200-Step `Part B v2` + `STATIC_HOPPER_PLAN` + `ABBA` Suite)
- **Tarball**: `/workspace/sr46_a3_pbf_v2_200.tar.gz` (`sha256=fdb630eb800997df5f9f86f15338d1e475fa2ef0205d946a9e304c9152d31e02`, `133K`, `preflight.py` `PASS`).
- **Source**: `sr-46/a3_pbf_v2_200` (`sr-46/a3-inplace-partb@ef05aa445`), exact matching kernel code to `Job 7` smoke (`Rule 10`).
- **Hypothesis & Expected Result**:
  - 20-trial 200-step `seed=0` 8xH100 DDP timing & `ABBA` parity suite across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`) comparing `g1_base`, `part_abc_v1` (`USE_V2=False`), `part_abc_v2` (`USE_V2=True` + `[H, T_far]` `b1_4d` unlock on `1_2b`), **`part_abc_v2_static` (`SR20_A3_STATIC_PLAN=1`, zero runtime `cuda.synchronize()`, zero `_FAR_STREAMS` pool on `520m`/`1_2b`, zero rank skew)**, and `g1_base_2` (`ABBA` control), followed by full 8-GPU `dev` scoring (`ok=True`, `causal_check=True`, `stateless_check=True`).
- **Next Step**:
  1. Poll `Job 8` at `>= 5 min` intervals (`Rule 8`, last poll `2026-12-05T16:36:33Z`: **`state=running`** on 8xH100 — never withdraw per `Rule 9`) and once completed, immediately submit our pre-packed next smoke (`Rule 3`), parse `/workspace/job8_result.json` with `/workspace/parse_job8_200.py`, lock `STATIC_HOPPER_PLAN` default in `sr20_full_attn_bwd.py` if `part_abc_v2_static` wins, and post the final 4-shape `Part B v2` + `Part C v3` + `STATIC_HOPPER_PLAN` `ABBA` table to `#f008a21`.

## 3. Clean Zero-Benchmark Production Drop-Ins & Integration Guide (`sr-46/INTEGRATION_A3.md`)
1. **`sr-46/a3_abc_v2_prod`** (`/workspace/sr46_a3_abc_v2_prod.tar.gz`, `sha256=e30741a069b893d3d1f00def1461eeeb27608758b2613a28cbd98e38b3bdfa4f`, `18` `.py` files, `preflight.py` `PASS`, `Part A + Part B v2 + Part C v3` (`75a1ffc42`: `ENABLE_DUAL_FWD=False`, `DUAL_WIN_RATIO=0.98`, `DUAL_MIN_SAVE_MS=0.15`, asymmetric `b1_4d` fwd `hd<=64 & GQA!=3` & `b1_4d` bwd `hd>=128`), `git merge-file` `rc=0` on `model.py` across `A4, A5, A6, A7, A9, A10, A11, A12` and `rc=0` on `inkling_attn_fused.py` across `A1 sr-45 gen7`, `A2 sr-53 joint`, and `A11 sr-62 abc`).
2. **`sr-46/a3_abc_prod`** (`/workspace/sr46_a3_abc_prod.tar.gz`, `sha256=eaaedb6974eed6a36ff0735d4aa31cc17f68b252407b43a7f8a2988ad1455e5e`, `18` `.py` files, `preflight.py` `PASS`, `USE_V2 = False` + `Part C v3` fallback).
3. **`sr-46/INTEGRATION_A3.md`**: Complete Area `A3` Lead host integration & `A1–A12` composability guide.
