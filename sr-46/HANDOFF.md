# sr-46 Kernel Area A3 (`the full-32K attention layers`, Part B + ABC Unified) Handoff

## 1. Completed GPU Runs (`ok=True`)
### A. `Job 4` — All-4-Shape 200-Step Timing & Parity (`sr46_a3_partb_all4_200.tar.gz`, `6ab78323...`, `sr-46/a3-inplace-partb@d15780d0a`)
- **Judge (`ok=True`)**: `error=None`, `killed=False`, `dev_access=[]`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`0.0`), `stateless_check=True` (`0.0`), `score_seconds=29.47s` (`25.5s`/worker), `dev_bpb=0.812776`, `dev_bpb_tool_args=0.908308`.
- **Steady-State 200-Step (`steps 21..200`, `seed=0`, max over 8 H100 ranks) `med_ms` & Parity (`g1_base` -> `part_a` -> `part_ab`)**:
  - **`130M` (`N=65536`)**: `201.896 ms` -> `200.146 ms` -> **`193.539 ms/step`** (**`1.0432x` faster than `g1_base` (`-8.357 ms/step`)**, **`1.0341x` / `-6.607 ms/step` faster than `part_a`**; `mem=18.38 GiB`; `dloss_step1=7.63e-6`, `dloss_max=0.00772`, `dloss_final=0.00287` — **`PASS`**).
  - **`300M` (`N=65536`)**: `340.364 ms` -> `337.649 ms` -> **`328.778 ms/step`** (**`1.0352x` faster than `g1_base` (`-11.586 ms/step`)**, **`1.0270x` / `-8.871 ms/step` faster than `part_a`**; `mem=36.72 GiB`; `dloss_step1=1.14e-5`, `dloss_max=0.12354 <= 0.14`, `dloss_final=0.04257` vs `part_a` `0.01815` bf16 drift).
  - **`520M` (`N=32768`)**: `1853.397 ms` -> `1839.547 ms` -> **`1785.847 ms/step`** (**`1.0378x` faster than `g1_base` (`-67.550 ms/step`)**, **`1.0301x` / `-53.700 ms/step` faster than `part_a`**; `mem=49.39 GiB`; `dloss_step1=7.63e-6`, `dloss_max=0.27625@130`, `dloss_final=0.00501 <= 0.01`).
  - **`1.2B` (`N=32768`, `HD=128`)**: `3672.982 ms` -> `3649.168 ms` -> **`3586.398 ms/step`** (**`1.0241x` faster than `g1_base` (`-86.584 ms/step`)**, **`1.0175x` / `-62.770 ms/step` faster than `part_a`**; `mem=33.66 GiB`; `dloss_step1=1.91e-6`, `dloss_max=0.36872` vs `part_a` `0.36795` inside `#8ed854e #13` `0.37–0.82` self-rerun band, `dloss_final=0.01634` vs `part_a` `0.01496`).

### B. `Job 3` — 8xH100 Smoke + 4-Shape `A3BENCH` (`sr46_a3_inplace_partb_smoke.tar.gz`, `cb317cdb...`)
- `ok=True`, `310` clocked `130M` steps in `60.01s` (`193.8 ms/step`), `1.07–1.16x` full-32K `fwdbwd` (`1.16–1.41x` `inference_mode`) and `1.09–1.11x` sliding-1024 `bwd_prep` across all 4 shapes (`#f008a21 #10`).

## 2. Active GPU Submission — `Job 5` (`sr46_a3_abc_unified_smoke`, Unified `Part A + B + C` Smoke + 5-Way `A3BENCH`)
- **Tarball**: `/workspace/sr46_a3_abc_unified_smoke.tar.gz` (`sha256=0d34af2efb17c050aa56534d7b2c1fa0799249e8f620e87c9e6fa73c79d4c6cb`, `129K`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`).
- **Source**: `sr-46/a3_abc_unified` on `sr-46/a3-inplace-partb@3511b21aa`.
- **Hypothesis & Expected Result**: Verifies unified `Part A + Part B + Part C` (`FAR_INPLACE` + `sr46_a3_inplace_fusions` `single_slice` + `sr20_full_attn_bwd` `b1_4d` / dual-stream `sm_margin` / static `_BWD_SCRATCH` + `_tok_bucket` / `_uninf` `nanotb.score` fix + `GL_*=False` exact fp32 unit test) on 8xH100 smoke lane (~5 min), printing 5-way `A3BENCH` (`packed`, `inplace`, `inplace_pb_mxs`, `inplace_pc_mxs`, `inplace_pbc_mxs`) + 60s clocked `130M` `part_abc` `ms/step`.
- **Immediate Next Step**: As soon as `Job 5` smoke returns `ok=True`, immediately submit pre-packed `/workspace/sr46_a3_abc_unified_200.tar.gz` (`fc87e1f5...`).

## 3. Pre-Packed Next Tarball Ready on Disk (Rule 4) — Unified `Part A + Part B + Part C` 200-Step All-4-Shape Suite
- **Tarball**: `/workspace/sr46_a3_abc_unified_200.tar.gz` (`sha256=fc87e1f5373fa575b8b7733e3049ceb4a2ee81a99d6153276b8d4567bd8caaa6`, `130K`, `budget.json`: `{"test_time_adaptation": false}`).
- Runs 200-step `seed=0` DDP trials across `130m` (`g1_base, part_ab, part_abc`) + `300m, 520m, 1_2b` (`g1_base, part_ab, part_abc, g1_base_2` `#8ed854e #13` `ABBA` self-rerun band with `qk_l2_clip = 16.0`), `/tmp` exec JIT override in both `train.py` & `model.py`, `_tok_bucket` + `if not need_bwd:` zero-benchmark `nanotb.score` fast-path, pre-barrier loader stop + `np.memmap` release, and pre-`TRAIN_DONE` `atexit` flush.
- **`sm_90a` `ptxas` Audit**: All 17 specializations across `far_desc_cu` (`26 regs`), `far_merge_inplace` (`106–121 regs`), `bwd_prep` (`64–94 regs`), and `far_grad_add3` (`80–95 regs`) compile with `0 B` stack frame, `0 B` spill stores, `0 B` spill loads on Hopper `sm_90a`.
- **Clean Zero-Benchmark Production Drop-In (`sr-46/a3_abc_prod`)**: Staged in `/workspace/a3_abc_prod` & synced to `sr-46/a3_abc_prod` (`18` `.py` files, `0.11 MiB`, `preflight.py` `PASS`) on top of `/opt/start/mainline/v1_130m` + `G1` + `G1h128` + `A3 Part A + Part B + Part C`.
