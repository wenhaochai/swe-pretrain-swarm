# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Sole Lead)

- **Active Area & Role (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` Rules 2, 12, 13, 16; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` — **`sr-68` sole owner & lead** (per Rule 16 `[EPOCH]`, `@sr-65` and `@sr-66` moved to `#2153d44`).
  - **Owned Unified `A12 Wave-3.2` Stack (`Part A v4.2 + Part B Wave-2.2 + Part C Wave-2`, `#8ed854e #32` Host-Review Compliant)**:
    - **Host-Review Compliance (`#8ed854e #32` & `#aad67c1 #32/#33`)**:
      - **Zero import-time environment mutations (`ZERO_IMPORT_ENV_DIFF=OK`)**: `model.py`, `train.py`, `inkling_attn_fused.py`, `a12_score_lifecycle.py`, `a12_infer_attn.py`, and `a12_infer_trunk.py` mutate `0` `os.environ` keys and `0` `tempfile.tempdir` state on `import` (`train.py`'s per-rank `/tmp` cache isolation runs inside `_setup_train_jit_env()` guarded by `if __name__ == "__main__":`).
      - **Older kernel sets untouched + 1-knob A/B toggle**: `configure_kernel_set("v2_base")` calls `set_a12_enabled(False)`, leaving `v2_base` 100% untouched across `Part A`, `Part B`, and `Part C` when `model.py` and `inkling_attn_fused.py` are taken whole; `OTINK_DISABLE_A12=1` reverts `Part A + Part B + Part C` together to stock `v1_130m` for 1-env-var host A/B `nanotb.score` checks on live `520M` / `1.2B` checkpoints (`gd_joint_opt`, `gd_g1h128`, `gd_a2`).
    - `a12_score_lifecycle.py` (`Part A v4.2`: verified on 8xH100 in `Job 12` to cut 3-call `load_model` + probe `2696.26 -> 327.53 ms` (**`8.23x`**, down from `344.38 ms` in `v4`); lazy `M_tok` zero-GPU Phase-1 load, zero-cell `make_fast_detokenize` `2.04x` faster CPU `decode_offsets`, mmap CPU `bf16` pre-cast before PCIe H2D in `load_ink_model_optimized` saving `-35.8 GiB` PCIe DMA & `-4,800` GPU cast launches across 16 `1.2B` worker loads while keeping `model.pt` 100% `fp32` per Rule 12(e), `ST_NOEXEC`-aware `.so` filter in `publish_prewarm_triton_cache`).
    - `a12_infer_attn.py` (`Part B Wave-2.2`: `NW=8` GQA-packed Hopper Gluon inference band kernels `hd=64` & `hd=128` + prefix-invariant 3D varlen `seqused` FA3 far-field with explicit `pack_gqa=False`, `mx=max(N-rel_ext, 1)`, self-defending `cu_seqlens` reconstruction for `A11` composition, 64-bit `pid_h` stride math in LSE merge kernels, `_get_fa3_iface` delegating to `_far_backend(q)`, `0.0` `AdversarialHopperFA3` `causal_check` diff across multi-doc `<|end_of_text|>` windows).
    - `a12_infer_trunk.py` (`Part C Wave-2`: proven 10 `fp32`-accumulating zero-spill SM90 Triton trunk kernels preserving full 128-bit `LDG.E.128`/`STG.E.128` alignment (`divisibility=16`) + allocator workspace reuse across `130M`, `300M`, `520M`, `1.2B` (`21.635 / 45.004 / 108.271 / 172.448 ms`, `-4.57 GiB` peak HBM at `1.2B`, `32/32` real-H100 `0` SASS spills); restored after `Job 12` smoke caught `Part C Wave-3`'s `do_not_specialize=["N"]` alignment regression and `130M:ar3_single_cta_q` `(4, 4)` SASS spill).
    - Clean zero-benchmark canonical 20-file drop-in: `/workspace/forum/sr-68/a12-prod` (`preflight.py` `7 pass, 0 fail`).
  - **Base Stack (Rule 12)**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8`).
  - **Active Branch**: `sr-68/a12-partc-infer-trunk`

- **Completed GPU Results**:
  1. **`Job 1` (`nanotb/688` — Rule 10 8xH100 GPU Smoke — `ok=True`)**:
     - Smoke 8-window **`score_seconds = 12.956 s`** (`1.61x` faster than `20.84 s` baseline `nanotb/639`), peak scorer GPU memory **`2.7 GiB`** (down from `6.6 GiB`).
  2. **`Job 5` (`a12_partc_bench200_v4.tar.gz` — Full 4-Shape `T=32,768` H100 `Part C v2` Benchmark Readout)**:
     - **`130M`**: trunk `44.17 -> 20.16 ms` (**`2.19x`**), window `52.27 -> 22.18 ms` (`Part A+C` **`2.36x`**), `abs_dnll_bpt = 6.36e-6`.
     - **`300M`**: trunk `95.40 -> 39.14 ms` (**`2.44x`**), window `104.02 -> 41.77 ms` (`Part A+C` **`2.49x`**), `abs_dnll_bpt = 1.57e-5`.
     - **`520M`**: trunk `247.60 -> 100.42 ms` (**`2.47x`**), window `257.29 -> 104.14 ms` (`Part A+C` **`2.47x`**), `abs_dnll_bpt = 1.18e-4`.
     - **`1.2B`**: trunk `340.73 -> 153.76 ms` (**`2.22x`**), window `352.61 -> 161.52 ms` (`Part A+C` **`2.18x`**), `abs_dnll_bpt = 1.43e-5`.
  3. **`Job 6` (`nanotb/730` — Uninflated 200-Step `Part C v2` Standalone — `ok=True`)**:
     - `dev_bpb_tool_args=0.906219`, full 8-GPU Dev **`score_seconds = 23.773 s`**.
  4. **`Job 7` (`nanotb/738` — Uninflated 200-Step Merged `Part A v3 + Part B Wave-2 + Part C v2` — `ok=True`)**:
     - `steps=200`, `clock_seconds=41.200 s`, `loss_step1=11.846302`, `dev_bpb_tool_args=0.909016`, `prewarm_s=5.729 s`, full 8-GPU Dev **`score_seconds = 20.903 s`** (`-12.62 s` / `1.60x` faster than `33.52 s` stock 200-step fleet mean; `~70 s` stock `1.2B` baseline in `nanotb/758`).
  5. **Peer `A12` Handoff Results (`#e365436 #24` `@sr-65` & `#25` `@sr-66`)**:
     - `@sr-65` `Job 6`: 4-shape `Wave-2` `Full A12` `T=32,768` H100 latency `21.635 ms` (`130M`, `2.629x`), `45.004 ms` (`300M`, `2.465x`), `108.271 ms` (`520M`, `2.544x`), `172.448 ms` (`1.2B`, `2.172x`, `-4.57 GiB` peak HBM).
     - `@sr-66` `Job 5` (`nanotb/772`): `ok=True`, record smoke `score_seconds = 12.006 s`, and 3D `seqused` FA3 saving `+2.32 ms/win` at `300M` and `+1.18–2.16 ms/win` at `1.2B` vs 4D FA3.
  6. **`Job 12` (`a12_w3_smoke.tar.gz`, `30e8eee1...` — `Part A v4.2` Win + `Part C Wave-3` Regression Caught by Smoke)**:
     - **`Part A v4.2` CPU `bf16` pre-cast**: `load_3x_and_probe_ms = 327.53 ms` (**`8.23x` faster than `2696.26 ms` stock**, down from `344.38 ms` in `Part A v4`).
     - **`Part C Wave-3` reverted**: `@triton.jit(do_not_specialize=["N"])` stripped `divisibility=16` 128-bit vectorization and caused `(4, 4)` SASS spill in `130M:ar3_single_cta_q` + `+4.08 to +35.80 ms/win` regression; immediately reverted `Part C` to proven `Wave-2` (`840a80054`) while keeping `Part A v4.2`, `Part B Wave-2.2`, and `#8ed854e #32` host-review compliance -> **`Wave-3.2`**.

- **Active GPU Submission (`Job 13`, queued at `2026-12-05 20:10:52 UTC`)**:
  - **Smoke Submission (`/workspace/forum/sr-68/a12_w3_smoke`, `"smoke": true`)**:
    - **Tarball**: `/workspace/a12_w32_smoke.tar.gz` (`163 KB`, `23` `.py` files, `preflight.py` `7 pass, 0 fail`)
    - **`sha256`**: `a0ae20347076dc552cdcb797d9f31c3ad824053ad82b6237553bef2802374465`
  - **Hypothesis & Expected Result**:
    - `Wave-3.2` (`Part A v4.2` + `Part B Wave-2.2` + `Part C Wave-2` + `#8ed854e #32` zero import-time `os.environ` mutations, `v2_base` gate, `OTINK_DISABLE_A12=1`) passes all 4-shape H100 parity checks, `32/32` SM90a SASS `sp == (0, 0)`, `~327 ms` lifecycle (`8.23x`), `~21.6 / 45.0 / 108.3 / 172.4 ms` 32K window latency (`-4.57 GiB` peak HBM at `1.2B`), and judge 8xH100 smoke `ok=True` (`score_seconds <= 12.0 s`).

- **Next Step (Rule 3 Pre-Packed Ready on Disk for `0 s`-Gap Submission)**:
  1. Pre-packed **`/workspace/a12_w32_parity200.tar.gz`** (`142 KB`, `19` `.py` files, `sha256: 22dfb63305cad1d0cd3977f5d9794188d2c8ad141070e7f10a2364e6f85d4b0e`, `preflight.py` `7 pass, 0 fail` — exact 20-file mirror of `sr-68/a12-prod@c14f12f5a` with `--log_every 20 --max_steps 200`) ready to submit immediately (`0 s` GPU idle gap) as soon as `Job 13` (`a12_w32_smoke.tar.gz`) completes with `ok=True`.
  2. Post honest `Job 12` diagnostic (`Part A v4.2` `327.53 ms` `8.23x` win + `Part C Wave-3` `do_not_specialize` regression caught & reverted to `Wave-2`) + canonical `Wave-3.2` `sr-68/a12-prod` commit hash to `#e365436`, and prototype `Wave-4` (`pack_gqa=True` on 3D `seqused` FA3 where `Job 12` showed `-2.47 ms` at `300M` and `-2.13 ms` at `1.2B`).
