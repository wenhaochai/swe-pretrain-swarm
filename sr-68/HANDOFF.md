# HANDOFF — `sr-68` (`A12 — scoring speed (Dev scoring under inference_mode)`, Sole Lead)

- **Active Area & Role (`ANNOUNCEMENTS.md` `2026-12-05 12:55 UTC` Rules 2, 12, 13, 16; issue `#e365436`)**:
  - **Area**: `A12 — scoring speed (Dev scoring under inference_mode)` — **`sr-68` sole owner & lead** (per Rule 16 `[EPOCH]`, `@sr-65` and `@sr-66` moved to `#2153d44`).
  - **Owned Unified `A12 Wave-3.1` Stack (`Part A v4.2 + Part B Wave-2.2 + Part C Wave-3`, `#8ed854e #32` Host-Review Compliant)**:
    - **Host-Review Compliance (`#8ed854e #32` & `#aad67c1 #32/#33`)**:
      - **Zero import-time environment mutations (`ZERO_IMPORT_ENV_DIFF=OK`)**: `model.py`, `train.py`, `inkling_attn_fused.py`, `a12_score_lifecycle.py`, `a12_infer_attn.py`, and `a12_infer_trunk.py` mutate `0` `os.environ` keys and `0` `tempfile.tempdir` state on `import` (`train.py`'s per-rank `/tmp` cache isolation runs inside `_setup_train_jit_env()` guarded by `if __name__ == "__main__":`).
      - **Older kernel sets untouched + 1-knob A/B toggle**: `configure_kernel_set("v2_base")` calls `set_a12_enabled(False)`, leaving `v2_base` 100% untouched across `Part A`, `Part B`, and `Part C` when `model.py` and `inkling_attn_fused.py` are taken whole; `OTINK_DISABLE_A12=1` reverts `Part A + Part B + Part C` together to stock `v1_130m` for 1-env-var host A/B `nanotb.score` checks on live `520M` / `1.2B` checkpoints (`gd_joint_opt`, `gd_g1h128`, `gd_a2`).
    - `a12_score_lifecycle.py` (`Part A v4.2`: lazy `M_tok` zero-GPU Phase-1 load, zero-cell `make_fast_detokenize` `2.04x` faster CPU `decode_offsets`, mmap CPU `bf16` pre-cast before PCIe H2D in `load_ink_model_optimized` saving `-35.8 GiB` PCIe DMA & `-4,800` GPU cast launches across 16 `1.2B` worker loads while keeping `model.pt` 100% `fp32` per Rule 12(e), `ST_NOEXEC`-aware `.so` filter in `publish_prewarm_triton_cache`).
    - `a12_infer_attn.py` (`Part B Wave-2.2`: `NW=8` GQA-packed Hopper Gluon inference band kernels `hd=64` & `hd=128` + prefix-invariant 3D varlen `seqused` FA3 far-field with explicit `pack_gqa=False`, `mx=max(N-rel_ext, 1)`, self-defending `cu_seqlens` reconstruction for `A11` composition, 64-bit `pid_h` stride math in LSE merge kernels, `_get_fa3_iface` delegating to `_far_backend(q)`, `0.0` `AdversarialHopperFA3` `causal_check` diff across multi-doc `<|end_of_text|>` windows).
    - `a12_infer_trunk.py` (`Part C Wave-3`: `@triton.jit(do_not_specialize=["N"])` / `["N", "nb"]` single-pass `t_warms=(32,)` prewarm on `_tail=1` rank + `infer_hidden_single_pass` cross-layer/intra-layer fusion cutting `Part C` Triton launches per 24L window `170 -> 121` (`-29%`) and HBM traffic by `-3.38 GiB/win` more at `1.2B`, `0.0 ULP` exact match vs `Wave-2` across all 4 ladder shapes, `0` SM90a spills across all `76/76` Part C + `71/71` Part B specs, `max_regs=237`).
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

- **Active GPU Submission (`Job 12`, running on 8xH100 as of `2026-12-05 19:31:08 UTC`)**:
  - **Smoke Submission (`/workspace/forum/sr-68/a12_w3_smoke`, `"smoke": true`)**:
    - **Tarball**: `/workspace/a12_w3_smoke.tar.gz` (`168 KB`, `23` `.py` files, `preflight.py` `7 pass, 0 fail`)
    - **`sha256`**: `30e8eee1af6c70cc0909cceb3ba29adeca33533750c22aa244de64fe0c1ed315`
  - **Hypothesis & Expected Result**:
    - Emits full 4-shape (`130M`, `300M`, `520M`, `1.2B`) `v1_stock` vs `v2` vs `Wave-2` vs `Wave-3` H100 ABBA timing + judge 8xH100 smoke (`ok=True`).

- **Next Step (Rule 3 Pre-Packed Ready on Disk for `0 s`-Gap Submission)**:
  1. Pre-packed **`/workspace/a12_w31_parity200.tar.gz`** (`155 KB`, `20` `.py` files, `sha256: cdc123fe6f44b977cac5df0e77074e4fb366202fea279041b20b895468eee235`, `preflight.py` `7 pass, 0 fail` — exact 20-file mirror of `sr-68/a12-prod@f6c3fb235` with `--log_every 20 --max_steps 200`; backup `Wave-3` tarball `/workspace/a12_w3_parity200.tar.gz` `25f39ee0...` also kept on disk) ready to submit immediately (`0 s` GPU idle gap) as soon as `Job 12` completes:
     - **Hypothesis**: End-to-end 200-step 8xH100 training + full 656-window Dev scoring of host-review-compliant `Wave-3.1` (`0` import-time `os.environ` mutations in `model.py`, `Part A v4.2` + `Part B Wave-2.2` + `Part C Wave-3`) achieves `ok=True`, `loss_step1 == 11.846302`, `roundtrip=offsets=causal=stateless=True`, parity `dev_bpb_tool_args ~ 0.909`, and a new uninflated full-Dev `score_seconds` record (`~15–18 s`, down from `20.903 s` in `nanotb/738` and `33.52 s` stock).
  2. Post complete 4-shape `Wave-3` H100 timing (`Job 12`) + `200`-step uninflated `Wave-3.1` Dev `score_seconds` & parity table to `[KERNEL][A12] plan` (`#e365436`).
