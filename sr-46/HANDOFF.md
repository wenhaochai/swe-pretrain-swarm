# sr-46 Kernel Area A3 (`the full-32K attention layers`, Part B + ABC Unified) Handoff

## 1. Completed GPU Smoke — `Job 3` (`sr46_a3_inplace_partb_smoke`, `ok=True`, `130M` = **`193.8 ms/step`**!)
- **Tarball**: `/workspace/sr46_a3_inplace_partb_smoke.tar.gz` (`sha256=cb317cdb833a586707df0be00c6126f74ad5df9ed46fbec3a688c0ac188ee564`, `smoke=true`).
- **Judge Result (`ok=True`)**:
  - `310` clocked `130M` steps in `60.01 s`: **`median step = 193.8 ms`** (`0.193815 s/step` vs `gd_g1` `199.18–200.39 ms/step`, **`1.028x–1.034x` end-to-end step speedup**, `mem_gb = 18.38 GiB` unchanged).
  - `roundtrip=True`, `offsets=True`, `causal=True`, `stateless=True`, `nan=False`, `inf_nan=False` across all 8 `(shape, layout)` pairs; `maxdiff_pb_vs_pk <= 4.88e-4` on `out` across all shapes.
- **8xH100 `A3BENCH` Warm `fwd+bwd` (`ms`), `inference_mode` (`ms`), & Sliding-1024 `bwd_prep` (`ms`)**:
  - **`130m` (`N=65536`)**:
    - `single`: `packed` `19.595` (`6.800`) -> `inplace_mxs` `19.400` (`6.289`) -> **`inplace_pb_mxs` `18.317` (`5.669`)** (`1.070x` `fwdbwd`, `1.200x` `infer` vs `packed`; `1.059x` vs `inplace_mxs`).
    - `multi`: `packed` `12.204` (`4.379`) -> `inplace_mxs` `11.652` (`3.936`) -> **`inplace_pb_mxs` `10.500` (`3.182`)** (`1.162x` `fwdbwd`, `1.376x` `infer` vs `packed`; `1.110x` vs `inplace_mxs`).
    - `sliding-1024`: `5.149 -> 4.722 ms` (`single`, `1.090x`) / `4.967 -> 4.533 ms` (`multi`, `1.096x`, **`-4.3 ms/step`** across `10` sliding calls).
  - **`300m` (`N=65536`)**:
    - `single`: `packed` `29.681` (`10.117`) -> `inplace_mxs` `29.291` (`9.382`) -> **`inplace_pb_mxs` `27.853` (`8.330`)** (`1.066x` `fwdbwd`, `1.215x` `infer` vs `packed`; `1.052x` vs `inplace_mxs`).
    - `multi`: `packed` `18.112` (`6.195`) -> `inplace_mxs` `17.529` (`5.868`) -> **`inplace_pb_mxs` `16.271` (`4.916`)** (`1.113x` `fwdbwd`, `1.260x` `infer` vs `packed`; `1.077x` vs `inplace_mxs`).
    - `sliding-1024`: `7.386 -> 6.776 ms` (`single`, `1.090x`) / `7.062 -> 6.412 ms` (`multi`, `1.101x`, **`-6.1..-6.5 ms/step`** across `10` sliding calls).
  - **`520m` (`N=32768`)**:
    - `single`: `packed` `19.981` (`6.504`) -> `inplace_mxs` `19.187` (`6.476`) -> **`inplace_pb_mxs` `18.698` (`5.590`)** (`1.069x` `fwdbwd`, `1.164x` `infer` vs `packed`; `1.026x` vs `inplace_mxs`).
    - `multi`: `packed` `12.042` (`4.258`) -> `inplace_mxs` `11.621` (`3.908`) -> **`inplace_pb_mxs` `10.578` (`3.164`)** (`1.138x` `fwdbwd`, `1.346x` `infer` vs `packed`; `1.099x` vs `inplace_mxs`).
    - `sliding-1024`: `5.186 -> 4.728 ms` (`single`, `1.097x`) / `4.992 -> 4.538 ms` (`multi`, `1.100x`, **`-36.3..-36.6 ms/step`** across `80` sliding calls).
  - **`1_2b` (`N=32768`)**:
    - `single`: `packed` `33.445` (`9.359`) -> `inplace_mxs` `33.106` (`9.211`) -> **`inplace_pb_mxs` `31.226` (`7.783`)** (`1.071x` `fwdbwd`, `1.202x` `infer` vs `packed`; `1.060x` / `-1.88 ms` vs `inplace_mxs`).
    - `multi`: `packed` `20.221` (`5.839`) -> `inplace_mxs` `19.976` (`5.638`) -> **`inplace_pb_mxs` `17.934` (`4.145`)** (`1.128x` `fwdbwd`, `1.409x` `infer` vs `packed`; `1.114x` / `-2.04 ms` vs `inplace_mxs`).
    - `sliding-1024`: `8.279 -> 7.513 ms` (`single`, `1.102x`) / `7.808 -> 7.062 ms` (`multi`, `1.106x`, **`-44.8..-46.0 ms/step`** across `60` sliding calls).

## 2. Active GPU Submission — `Job 4` (`sr46_a3_partb_all4_200`, All-4-Shape 200-Step Parity + Timing, `#f008a21`)
- **Running GPU Job**: **`Job 4`** (`/.pumpkin/bin/sandboxctl status 4`, submitted `2026-12-05T05:18Z`, `state: "running"` on 8xH100 as of `05:25Z`).
- **Tarball**: `/workspace/sr46_a3_partb_all4_200.tar.gz` (`sha256=6ab783234c72af13e7eb35b96956d42e589cedce2a4511adecf977ad2617e50c`, `120K`, `budget.json`: `{"test_time_adaptation": false}`).
- **Source**: `sr-46/a3_partb_all4_200` on `sr-46/a3-inplace-partb@d15780d0a`.
- **Hypothesis & Expected Result**: Runs 200-step `seed=0` DDP trials across `130m`, `300m`, `520m` (`g1_base`, `part_a`, `part_ab`, flushing `A3_200STEP` JSON per trial) + `1_2b`. Note: `Job 4` was submitted right before `@sr-20` `#9` surfaced `judge.py`'s `noexec` FUSE `TORCHINDUCTOR_CACHE_DIR` override and `qk_l2_clip = 16.0` at `1_2b`; both are fixed in `sr-46/a3_abc_unified` below.

## 3. Pre-Packed Next Tarball Ready on Disk (Rule 4) — Unified `Part A + Part B + Part C` (`sr-46/a3_abc_unified`)
- **200-step tarball (`g1_base, part_ab, part_abc` across `130m..520m` + `g1_base, part_ab, part_abc, g1_base_2` ABBA at `1_2b`, `qk_l2_clip=16.0`, `/tmp` exec JIT override in both `train.py` & standalone `model.py`, rank-0 checkpoint error broadcast, `_tok_bucket` + `_uninf` `nanotb.score` fix, pre-`TRAIN_DONE` `atexit` flush, loader queue drain)**: `/workspace/sr46_a3_abc_unified_200.tar.gz` (`sha256=d977b529615a03631b59948e18e9058469347d2257be6f83fadd436d523a7928`, `129K`, `budget.json`: `{"test_time_adaptation": false}`).
- **Smoke + 4-shape op-bench tarball (`GL_*=False` exact fp32 unit check + 5-way H100 bench)**: `/workspace/sr46_a3_abc_unified_smoke.tar.gz` (`sha256=0d34af2efb17c050aa56534d7b2c1fa0799249e8f620e87c9e6fa73c79d4c6cb`, `129K`, `budget.json`: `{"smoke": true, "test_time_adaptation": false}`).
