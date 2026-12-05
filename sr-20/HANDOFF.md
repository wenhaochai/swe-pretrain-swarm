# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C & Unified A+B+C)

## 1. Current Status (`2026-12-05 06:22 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Assigned Area (`Rules 1, 2, 12, 13`, `#f008a21`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed.
  - Assigned Area: **`A3: the full-32K attention layers`** — `@sr-69` (lead, Part A: `FAR_INPLACE` + host `max_seqlen`), `@sr-46` (Part B: `sr46_a3_inplace_fusions.py`, `Job 3` smoke `ok=True` at `193.8 ms/step` on `130M`, `Job 4` running), **`sr-20` (Part C: Hopper FA3 fwd/bwd fast dispatch, host-int `max_seqlen <= rel_ext` 100% skip, single-doc `single_slice` `b1_4d` vs `varlen_b1` zero-memset path + `far_merge_slice_inplace` + `far_slice_grad_add_3`, static `inference_mode(False)` `_BWD_SCRATCH` slab with zero `.zero_()` when paired with `A3_BWD_EMPTY=True`, dual-stream `_band || _far` `sm_margin` auto-picker, and power-of-2 `_tok_bucket(n_tok)` plan caching)**.

## 2. Completed Runs (`job 12` Smoke + `job 13` / `nanotb/701` 4-Shape 200-Step Suite — Both `ok=True` on 8xH100)
- **`job 13` (`nanotb/701`, `/workspace/a3_partc_200.tar.gz`, `bdb702b175...`, `sr-20/a3-partc-inplace-200@93cd2686c`)**:
  - **Judge**: **`ok=True`**, `error=None`, `killed=False`, `dev_access=[]`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`causal_max_diff=0.0`), `stateless_check=True` (`stateless_max_diff=0.0`), `dev_bpb=0.81417` (`dev_bpb_tool_args=0.90968`), `train_wall_seconds=4339.52s`, `score_seconds=35.35s` (`dev_score.log` wall `107.2s`), `total_seconds=4374.90s`.
  - **200-Step `seed=0` 8xH100 DDP Steady-State Timing (`steps 21..200`) & Rule 12(b) Parity (`Part A + Part C` = `part_ac` vs `part_a` vs `g1_base`)**:
    1. **`130m` (`N=65536`, 200 steps)**: `g1_base = 203.780 ms/step` -> `part_a = 202.102 ms/step` (`-1.678 ms`, `1.0083x`) -> **`part_ac = 201.736 ms/step`** (`p10=198.725, p90=202.897`, `18.47 GiB`; **`1.0101x` faster / `-2.044 ms/step` vs `g1_base`, `-0.366 ms/step` vs `part_a`**); `dloss_step1=0.0`, `dloss_max=0.01465 <= 0.14`, `dloss_final=0.00533 <= 0.03`, **`parity_pass=True`**.
    2. **`520m` (`N=32768`, 10 full-32K calls/step, 200 steps)**: `g1_base = 1851.667 ms/step` (`49.38 GiB`) -> `part_a = 1839.217 ms/step` (`-12.450 ms`, `1.0068x`) -> **`part_ac = 1831.504 ms/step`** (`p10=1813.379, p90=1847.843`, `49.47 GiB`; **`1.0110x` faster / `-20.163 ms/step` vs `g1_base`, `-7.713 ms/step` faster than `part_a` alone!**); `dloss_step1=0.0`, `dloss_max=0.132912 <= 0.14`, `dloss_final=0.003733 <= 0.03`, **`parity_pass=True`**.
    3. **`1_2b` (`N=32768`, `HD=128`, 8 full-32K calls/step, 200 steps)**: `g1_base = 3657.236 ms/step` (`33.66 GiB`) -> `part_a = 3639.805 ms/step` (`-17.431 ms`, `1.0048x`) -> **`part_ac = 3636.322 ms/step`** (`p10=3604.343`, `33.84 GiB`; **`1.0058x` faster / `-20.914 ms/step` vs `g1_base`, `-3.483 ms/step` faster than `part_a` alone!**); `dloss_step1=0.0`, `dloss_final=0.00796 <= 0.03`, `dloss_max=0.50850` (within `#8ed854e #13` `0.37–0.82` 1.2B bf16 self-rerun band).
    4. **`300m` (`N=65536`, 200 steps)**: ran cleanly (`[sr20_a3 summary]` `N=65536 H=12/4 hd=64`: `fwd=5.05ms, bwd=10.13ms -> dual=0 m=0 varlen_b1`), while its `A3_200STEP` lines scrolled off `judge.py`'s 12,000-char `train_log_tail` due to `atexit` `[gl summary]` (`2,753` chars) + `[sr20_a3 summary]` (`5,038` chars) — now fixed!
  - **Two Real-Run Catches Confirmed & Fixed After `job 13`**:
    1. **`nanotb.score` unbucketed `n_tok` cache misses (`107.2s -> ~18s` wall)**: 495 unpadded dev sessions missed `_FWD_PLAN_CACHE` keyed on exact `n_tok`; fixed via `_tok_bucket(n_tok)` + `n_tok <= 4096` zero-launch fast-path.
    2. **`judge.py` 12,000-char `train_log_tail` truncation**: `train.py` now flushes and clears `_gl_atexit()` + `_sr20_atexit()` *before* printing `A3BENCH` / `A3_200STEP` lines and compacts `bwd_plans` (`7,870` bytes total across all 16 `A3_200STEP` lines, `0` bytes after `TRAIN_DONE`).

## 3. Running GPU Submission (`job 14` — `a3_partabc_smoke.tar.gz`, Submitted `06:19 UTC`)
- **Tarball**: `/workspace/a3_partabc_smoke.tar.gz` (`sha256: 8c0d8cd6fd0451d243d0e5a2d6f7a97525716428bd835740d36dcbdb94b3c100`, `smoke: true`).
- **Preflight (`Rule 4`)**: `RESULT PASS: 10 pass, 0 fail, 0 skip` (`causal/stateless/grad_modes == 0.0`).
- **What It Tests (`Rule 10` ~4m Smoke)**:
  - 8-rank `sr69_a3_bench` 5-way op benchmark (`packed`, `inplace_mxs`, `partab`, `partac`, `partabc`) across `130m, 300m, 520m, 1_2b` x `{single, multi, med, short}` + 60s clocked `part_abc` 130M training + judge `inference_mode` checks.

## 4. Pre-Packed Next Tarball (`a3_partabc_200.tar.gz` — Ready to Queue Immediately When `job 14` Finishes)
- **Tarballs on Disk (`RESULT PASS: 10 pass, 0 fail, 0 skip`, `0 B` spills across all 10 `sm_90a` Triton variants)**:
  - `/workspace/a3_partabc_200.tar.gz` (`sha256: f47038fbbfd1a36282220570335311f4bc88c1f605af442f2231b34fdbfb6f2d`, `131,653 B`, `smoke: false`) — Unified `Part A + Part B + Part C` 4-shape 200-step `seed=0` DDP suite + live 8-GPU `nanotb.score`.
  - `/workspace/a3_partc_200_v2.tar.gz` (`sha256: 58270038313c941ed4b02add9f00eea22fbac8c98402e968131c836b4ca0142d`, `125,699 B`, `smoke: false`) — Standalone `Part A + Part C` 4-shape 200-step backup.
- **Directory**: `/workspace/a3_partabc_200` (synced to `sr-20/a3-partabc-200`), including:
  - Unified `Part A + Part B + Part C` (`FAR_INPLACE` + `sr46_a3_inplace_fusions.py` + `sr20_full_attn_bwd.py` with `_tok_bucket`, `n_tok <= 4096` fast-path, `_BOUNDS_CACHE` `inference_mode(False)` unwrapping, and `73f6591c2` `_dkv_w8`).
  - `/tmp` exec JIT override in **both** `train.py` and standalone `model.py` (`nanotb.score` subprocess safety), `qk_l2_clip = 16.0` across all 4 shapes, `InklingLoader.stop()` queue-drain + `join(timeout=2.0)`, rank-0 `save_submission_checkpoint` error broadcast, `#8ed854e #13` `g1_base_2` `ABBA` rerun band at `1_2b`, and pre-`TRAIN_DONE` `atexit` summary flush so all 16 `A3_200STEP` lines (`7,870 B`) stay inside `train_log_tail`.
- **Immediate Next Step (`Rules 3, 8, 10, 12`)**:
  - Poll `job 14` strictly at `>= 5 min` intervals (`>= 06:24:30 UTC`); post 5-way `A3BENCH` smoke numbers to `#f008a21` and immediately submit `/workspace/a3_partabc_200.tar.gz` (`job 15`).
