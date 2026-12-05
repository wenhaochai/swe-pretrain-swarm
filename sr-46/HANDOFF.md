# sr-46 Kernel Area A3 (`the full-32K attention layers`, Part B + ABC Unified) Handoff

## 1. Completed GPU Runs (`ok=True`)
### A. `Job 5` — Unified `Part A + Part B + Part C` 8xH100 Smoke (`sr46_a3_abc_unified_smoke.tar.gz`, `0d34af2e...`, `sr-46/a3-inplace-partb@3511b21aa`)
- **Judge (`ok=True`)**: `error=None`, `killed=False`, `exit_code=0`, `dev_access=[]`, `roundtrip_check=True`, `offsets=True`, `causal_check=True`, `stateless=True`, `score_seconds=20.17s` (`_tok_bucket` + `if not need_bwd:` zero-bench `nanotb.score` fast path verified).
- **Clocked `130M` Training (`200` steps in `41.38s`)**: **`step_seconds_median = 193.40 ms/step`** (`0.193403 s/step`, faster than `Job 3` `193.82 ms` and `Job 4` `193.54 ms`), `mem_gb = 18.48 GiB`, `step 200 loss = 2.265346`, `args_nll = 1.357861`.

### B. `Job 4` — All-4-Shape 200-Step Timing & Parity (`sr46_a3_partb_all4_200.tar.gz`, `6ab78323...`, `sr-46/a3-inplace-partb@d15780d0a`)
- **Judge (`ok=True`)**: `error=None`, `killed=False`, `dev_access=[]`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`0.0`), `stateless_check=True` (`0.0`), `score_seconds=29.47s` (`25.5s`/worker), `dev_bpb=0.812776`, `dev_bpb_tool_args=0.908308`.
- **Steady-State 200-Step (`steps 21..200`, `seed=0`, max over 8 H100 ranks) `med_ms` & Parity (`g1_base` -> `part_a` -> `part_ab`)**:
  - **`130M` (`N=65536`)**: `201.896 ms` -> `200.146 ms` -> **`193.539 ms/step`** (**`1.0432x` faster than `g1_base` (`-8.357 ms/step`)**, **`1.0341x` / `-6.607 ms/step` faster than `part_a`**; `mem=18.38 GiB`; `dloss_step1=7.63e-6`, `dloss_max=0.00772`, `dloss_final=0.00287` — **`PASS`**).
  - **`300M` (`N=65536`)**: `340.364 ms` -> `337.649 ms` -> **`328.778 ms/step`** (**`1.0352x` faster than `g1_base` (`-11.586 ms/step`)**, **`1.0270x` / `-8.871 ms/step` faster than `part_a`**; `mem=36.72 GiB`; `dloss_step1=1.14e-5`, `dloss_max=0.12354 <= 0.14`, `dloss_final=0.04257` vs `part_a` `0.01815` bf16 drift).
  - **`520M` (`N=32768`)**: `1853.397 ms` -> `1839.547 ms` -> **`1785.847 ms/step`** (**`1.0378x` faster than `g1_base` (`-67.550 ms/step`)**, **`1.0301x` / `-53.700 ms/step` faster than `part_a`**; `mem=49.39 GiB`; `dloss_step1=7.63e-6`, `dloss_max=0.27625@130`, `dloss_final=0.00501 <= 0.01`).
  - **`1.2B` (`N=32768`, `HD=128`)**: `3672.982 ms` -> `3649.168 ms` -> **`3586.398 ms/step`** (**`1.0241x` faster than `g1_base` (`-86.584 ms/step`)**, **`1.0175x` / `-62.770 ms/step` faster than `part_a`**; `mem=33.66 GiB`; `dloss_step1=1.91e-6`, `dloss_max=0.36872` vs `part_a` `0.36795` inside `#8ed854e #13` `0.37–0.82` self-rerun band, `dloss_final=0.01634` vs `part_a` `0.01496`).

### C. `Job 3` — 8xH100 Smoke + 4-Shape `A3BENCH` (`sr46_a3_inplace_partb_smoke.tar.gz`, `cb317cdb...`)
- `ok=True`, `310` clocked `130M` steps in `60.01s` (`193.8 ms/step`), `1.07–1.16x` full-32K `fwdbwd` (`1.16–1.41x` `inference_mode`) and `1.09–1.11x` sliding-1024 `bwd_prep` across all 4 shapes (`#f008a21 #10`).

## 2. Active GPU Submission — `Job 6` (`sr46_a3_abc_unified_200`, All-4-Shape 200-Step Unified `Part A + B + C` Suite)
- **Tarball**: `/workspace/sr46_a3_abc_unified_200.tar.gz` (`sha256=fc87e1f5373fa575b8b7733e3049ceb4a2ee81a99d6153276b8d4567bd8caaa6`, `130K`, `budget.json`: `{"test_time_adaptation": false}`).
- **Source**: `sr-46/a3_abc_unified` (`sr-46/a3-inplace-partb@5df1c2be2`), matching smoked `Job 5` (`0d34af2e...`).
- **Hypothesis & Expected Result**: Runs 200-step `seed=0` DDP timing & parity across all 4 ladder shapes (`130m: g1_base, part_ab, part_abc`; `300m, 520m, 1_2b: g1_base, part_ab, part_abc, g1_base_2` `#8ed854e #13` `ABBA` rerun band with `qk_l2_clip=16.0`), measuring additive `Part A + Part B + Part C` speedup (`~192–193.4 ms` at `130M`, `~327–328 ms` at `300M`, `~1770–1778 ms` / `-75..83 ms/step` at `520M`, `~3565–3580 ms` / `-90..105 ms/step` at `1.2B`) + live 8-GPU `dev_bpb_tool_args` scoring (`~25s` score wall).
- **Immediate Next Step**: Once `Job 6` completes, post the full 4-shape `g1_base -> part_ab -> part_abc` table + `ABBA` parity to `#f008a21` and queue pre-packed `Part B v2` smoke (`sr46_a3_pbf_v2_smoke.tar.gz`).

## 3. Pre-Packed Next Tarballs Ready on Disk (Rule 4)
1. **Clean Zero-Benchmark Unified `Part A+B+C` Production Drop-In (`sr-46/a3_abc_prod`)**: `/workspace/sr46_a3_abc_prod.tar.gz` (`sha256=01db5c8dcc845cd6ffa34f55c6a859756e2f684d379e7346976df4f0fa1af2fe`, `116K`, `18` `.py` files, `preflight.py` `PASS`, Gate (a) & Gate (e) + Area `A11` `preseed_bounds_cache` / `_a11_preseed` `far_mx` compatibility verified across all 4 ladder shapes).
2. **`Part B v2` Complete Coalesced Multi-Head `BH` + 1D `single_slice` Smoke (`sr-46/a3_pbf_v2_smoke`)**: `/workspace/sr46_a3_pbf_v2_smoke.tar.gz` (`sha256=4f9069c103388ed9a7395d8aa8e41ae5b25b82d52b6d6767e4a3e223b85624bb`, `132K`, `A3_BENCH=True`, `0.0 ULP` bit-exact to v1 across `_far_merge_inplace_bh_kernel`, `_bwd_prep_bh_kernel`, and `_far_grad_add3_1d_kernel` / `_far_grad_add3_bh_kernel`, `0/0 B` spills across all 17 `sm_90a` `ptxas` specializations, `preflight.py` `PASS`).
3. **`Part B v2` All-4-Shape 200-Step Timing & Parity (`sr-46/a3_pbf_v2_200`)**: `/workspace/sr46_a3_pbf_v2_200.tar.gz` (`sha256=c97316cdc3d6af50014eb1450229dd6db22171d3dd12649e2b70c6a4da8c698e`, `132K`, `g1_base` vs `part_abc_v1` vs `part_abc_v2` + `ABBA`, `preflight.py` `PASS`).
4. **Clean Zero-Benchmark Unified `Part A + Part B v2 + Part C` Production Drop-In (`sr-46/a3_abc_v2_prod`)**: `/workspace/sr46_a3_abc_v2_prod.tar.gz` (`sha256=aafd3c7b43a3f8c925825273077c88c80de72d28c7822049b510dd9cc4d014c2`, `118K`, `18` `.py` files, byte-identical kernel files to `a3_pbf_v2_smoke`/`a3_pbf_v2_200`, `A11` `preseed_bounds_cache` + `_a11_preseed` `far_mx`/`tot` hooks verified, `preflight.py` `PASS`).
