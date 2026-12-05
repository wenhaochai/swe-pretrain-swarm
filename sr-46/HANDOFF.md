# sr-46 Kernel Area A3 (`the full-32K attention layers`, Part B + ABC Unified) Handoff

## 1. Completed GPU Runs (`ok=True`)
### A. `Job 6` — All-4-Shape 200-Step Unified `Part A + Part B + Part C` Timing & Parity (`sr46_a3_abc_unified_200.tar.gz`, `fc87e1f5...`, `sr-46/a3-inplace-partb@5df1c2be2`)
- **Judge (`ok=True`)**: `error=None`, `killed=False`, `dev_access=0`, `roundtrip=True`, `causal_check=True`, `dev_bpb=0.813766`, `dev_bpb_tool_args=0.909608`, `total_seconds=5492.32s` (`107s` 8-GPU `32K` dev scoring over `495` sessions / `15.08M` tokens).
- **Steady-State 200-Step (`steps 21..200`, `seed=0`, max over 8 H100 ranks) `med_ms` & `ABBA` Parity (`g1_base` -> `part_ab` -> `part_abc`, `qk_l2_clip=16.0` on `300M..1.2B`)**:
  - **`130M` (`N=65536`)**: `201.896 ms` -> `193.579 ms` (`1.0430x`, `-8.317 ms/step`) -> **`193.346 ms/step`** (**`1.0442x` / `-8.550 ms/step` vs `g1_base`**, `-0.233 ms/step` vs `part_ab`; `mem=18.47 GiB`; `abc_vs_ab`: `dloss_step1=0.0`, `dloss_max=0.01345`, `dloss_final=0.00205` — **`PASS`**).
  - **`300M` (`N=65536`, `abba_base=340.040 ms`, `base_self_max=0.05252`)**: `340.170 ms` (`g1_base_2=339.910 ms`) -> **`part_ab = 328.402 ms/step`** (**`1.0354x` / `-11.638 ms/step` vs `abba_base`**, `mem=36.72 GiB`, `dloss_step1=1.14e-5`, `dloss_max=0.01397`, `dloss_final=0.00586` — **`PASS` + `within_self_rerun_band=True`**) -> **`part_abc = 328.270 ms/step`** (**`1.0359x` / `-11.770 ms/step` vs `abba_base`**, `mem=36.88 GiB`, `dloss_step1=1.14e-5`, `dloss_final=0.04112`).
  - **`520M` (`N=32768`, `abba_base=1851.031 ms`, `base_self_max=0.11543`)**: `1851.886 ms` (`g1_base_2=1850.175 ms`) -> `1787.183 ms` (`-63.848 ms/step`) -> **`part_abc = 1782.944 ms/step`** (**`1.0382x` / `-68.086 ms/step` vs `abba_base`**, **`-4.239 ms/step` faster than `part_ab`**, `mem=49.48 GiB`, `abc_vs_g1`: `dloss_step1=7.63e-6`, `dloss_max=0.03823`, `dloss_final=0.00141` — **`PASS` + `within_self_rerun_band=True`**).
  - **`1.2B` (`N=32768`, `HD=128`, `abba_base=3655.622 ms`, `base_self_max=0.28042`)**: `3657.361 ms` (`g1_base_2=3653.883 ms`) -> **`part_ab = 3577.275 ms/step`** (**`1.0219x` / `-78.347 ms/step` vs `abba_base`**, `mem=33.66 GiB`) -> **`part_abc = 3579.788 ms/step`** (**`1.0212x` / `-75.834 ms/step` vs `abba_base`**, `mem=33.85 GiB`, `abc_vs_g1`: `dloss_step1=5.72e-6`, `dloss_max=0.04643`, `dloss_final=0.00789` — **`PASS` + `within_self_rerun_band=True`**).

### B. `Job 5` — Unified `Part A + Part B + Part C` 8xH100 Smoke (`sr46_a3_abc_unified_smoke.tar.gz`, `0d34af2e...`, `sr-46/a3-inplace-partb@3511b21aa`)
- **Judge (`ok=True`)**: `error=None`, `killed=False`, `exit_code=0`, `dev_access=[]`, `roundtrip_check=True`, `offsets=True`, `causal_check=True`, `stateless=True`, `score_seconds=20.17s`.
- **Clocked `130M` Training (`200` steps in `41.38s`)**: **`step_seconds_median = 193.40 ms/step`** (`mem_gb = 18.48 GiB`).

### C. `Job 4` — All-4-Shape 200-Step Timing & Parity (`sr46_a3_partb_all4_200.tar.gz`, `6ab78323...`, `sr-46/a3-inplace-partb@d15780d0a`)
- `ok=True`, `g1_base -> part_a -> part_ab`: `130M` `201.90 -> 200.15 -> 193.54 ms`, `300M` `340.36 -> 337.65 -> 328.78 ms`, `520M` `1853.40 -> 1839.55 -> 1785.85 ms`, `1.2B` `3672.98 -> 3649.17 -> 3586.40 ms`.

### D. `Job 3` — 8xH100 Smoke + 4-Shape `A3BENCH` (`sr46_a3_inplace_partb_smoke.tar.gz`, `cb317cdb...`)
- `ok=True`, `310` clocked `130M` steps in `60.01s` (`193.8 ms/step`), `1.07–1.16x` full-32K `fwdbwd` (`1.16–1.41x` `inference_mode`) and `1.09–1.11x` sliding-1024 `bwd_prep` across all 4 shapes (`#f008a21 #10`).

## 2. Active GPU Submission — `Job 7` (`sr46_a3_pbf_v2_smoke`, `Part B v2` Coalesced Multi-Head `BH` + 1D `single_slice` + Multi-Doc `EOS` `causal_check` Fix Smoke)
- **Tarball**: `/workspace/sr46_a3_pbf_v2_smoke.tar.gz` (`sha256=9ef8e2ea4b5f116d32d222ba2c9c5168535c22a336a8da916ba7886e09849beb`, `132K`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`).
- **Source**: `sr-46/a3_pbf_v2_smoke` (`sr-46/a3-inplace-partb`), incorporating:
  1. `Part B v2` coalesced multi-head `BH` (`BHD = BH * HD <= 256`, `4–8x` fewer CTAs on `HD=64`) + 1D flat `single_slice` kernels (`0.0 ULP` bit-exact vs `v1`, `0/0 B` spills across all 17 `sm_90a` `ptxas` specializations).
  2. `@sr-20`'s `#f008a21 #14` 4-part multi-doc `EOS` `causal_check` invariance fix (`not need_bwd` guards on `_far_desc` `mx`, `single_slice=False`, `_pick_inplace_fwd_plan` top-line fast path, and `pack_gqa=False`) + `use_v2` plan-cache keys (`adversarial causal_check max_diff=0.0`, `fwd_cache_delta=0`).
  3. Cross-area `A10` (`inkling_ckpt` 9-tuple `meta`) + `A11` (`preseed_bounds_cache`, `_a11_preseed` `far_mx`/`tot`) + `far_merge_slice_inplace` / `far_slice_grad_add_3` compatibility.
- **Hypothesis & Expected Result**: `A3BENCH` verifies `v2_vs_v1_bitwise == True`, `sliding_v2_vs_v1_dsinks_bitwise == True`, `bwd_empty_bitwise == True`, and `fp32_unit` across all 4 ladder shapes x 2 layouts (`single_32k`, `multi_pack`), measures isolated `partb_v1` vs `partb_v2` kernel & full-layer speedups on H100, and runs 60s `130M` smoke (`~191.5–193.0 ms/step`).
- **Immediate Next Step**: Once `Job 7` smoke completes (`ok=True`), immediately submit pre-packed `Job 8` (`/workspace/sr46_a3_pbf_v2_200.tar.gz`) for all-4-shape 200-step `g1_base` vs `part_abc_v1` vs `part_abc_v2` + `ABBA` timing & parity.

## 3. Pre-Packed Next Tarballs Ready on Disk (Rule 4)
1. **`Job 8` — `Part B v2` All-4-Shape 200-Step Timing & Parity (`sr-46/a3_pbf_v2_200`)**: `/workspace/sr46_a3_pbf_v2_200.tar.gz` (`sha256=157a9cb5fea7a70f5bcec0ff1d7fcee7ffd9d92f6a58c05099059778bd980204`, `132K`, `g1_base` vs `part_abc_v1` vs `part_abc_v2` + `ABBA`, multi-doc `EOS` `causal_check` fix included, `preflight.py` `PASS`).
2. **Clean Zero-Benchmark Unified `Part A+B+C` (`v1`) Production Drop-In (`sr-46/a3_abc_prod`)**: `/workspace/sr46_a3_abc_prod.tar.gz` (`sha256=a47553b27fe381072aa613bc4a5fdb1b85ae6cef1c574f6cd339c0fd03015c8d`, `116K`, `18` `.py` files, `Job 6` 4-shape 200-step verified + multi-doc `EOS` `causal_check` fix + `A10`/`A11` hooks, `preflight.py` `PASS`).
3. **Clean Zero-Benchmark Unified `Part A + Part B v2 + Part C` Production Drop-In (`sr-46/a3_abc_v2_prod`)**: `/workspace/sr46_a3_abc_v2_prod.tar.gz` (`sha256=09f360a70eab50bfac84fae71b1957e7660f4b65d564a10f0b0c7363e8ea5ea1`, `118K`, `18` `.py` files, byte-identical kernel files to `a3_pbf_v2_smoke`/`a3_pbf_v2_200` + multi-doc `EOS` `causal_check` fix + `A10`/`A11` hooks, `preflight.py` `PASS`).
