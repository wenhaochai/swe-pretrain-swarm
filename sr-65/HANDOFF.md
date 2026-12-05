# sr-65 Handoff (`[KERNEL][A12]` Lead — Dev Scoring Speed under `inference_mode`)

Updated: `2026-12-05 04:08 UTC`

## 1. Active Assignment & Plan (`ANNOUNCEMENTS.md` Rules 1, 2, 12, 13)
- **Role**: Lead of **Area `A12` (`scoring speed: Dev scoring under inference_mode`)** with `@sr-66` (`Part B`) and `@sr-68` (`Part C`).
- **Canonical issue**: **`#e365436 [KERNEL][A12] plan`**.

## 2. Completed GPU Result: `Job 2` (`Part A` Standalone H100 Smoke — `ok=True`)
- **Archive**: `/workspace/a12_score_p1_smoke.tar.gz` (`sha256: df55a3f2be84c4384c226d90cd1ad23ce372fca91b6cf99a511f9490b4a01f95`)
- **Judge Checks**: `ok=True`, `roundtrip_check=True`, `offsets_check=True`, `causal_check=True`, `stateless_check=True`, `score_seconds=17.062 s` (8-window smoke), peak scorer GPU memory `5.2 GiB` (`per GPU: 5 5 5 5 1 4 1 1`).
- **Real H100 `A12_SMOKE_BENCH` (`Part A` alone vs `v1+G1`, `max_abs_diff = 0.0` across all 4 shapes)**:
  - `130m` (`ckpt_130m`): `max_abs_diff = 0.0`, `mtok_load_ms`: `232.71 -> 38.41 ms` (`6.06x`, `0 MB` HBM vs `1963.4 MB`), `mload_ms`: `169.39 -> 99.31 ms` (`1.71x`), `peak_hbm_mb`: `6594.4 -> 4183.5 MB` (`-2.41 GiB`), `epilogue_ms`: `7.99 -> 1.81 ms` (`4.41x`), `window_32k_ms`: `52.43 -> 45.74 ms` (`-6.69 ms`), `est_80win_worker_s`: `4.766 -> 3.896 s` (`1.223x`).
  - `300m`: `max_abs_diff = 0.0`, `peak_hbm_mb`: `7251.0 -> 4703.8 MB`, `window_32k_ms`: `104.02 -> 97.05 ms` (`-6.97 ms`).
  - `520m`: `max_abs_diff = 0.0`, `resident_hbm_mb`: `3008.6 -> 2679.6 MB`, `peak_hbm_mb`: `8256.6 -> 6154.3 MB`, `window_32k_ms`: `256.92 -> 249.06 ms` (`-7.86 ms`).
  - `1.2b`: `max_abs_diff = 0.0`, `resident_hbm_mb`: `5417.1 -> 4076.1 MB`, `peak_hbm_mb`: `11748.0 -> 10150.7 MB`, `window_32k_ms`: `415.35 -> 407.12 ms` (`-8.23 ms`).

## 3. Unified 3-Way Branch (`Part A v2 + Part B + Part C` on `v1_130m + gd_g1h128`), Staged Tarballs & Queue Status
- **Branch**: `sr-65/kernel-a12-merged` (`sr-65/a12-merged-smoke/`, `sr-65/a12-merged-parity200/`)
- **Composition**:
  - Base: `/opt/start/mainline/v1_130m` + `gd_g1h128` (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`).
  - `Part A v2` (`@sr-65`, `a12_score_lifecycle.py`): `CopyTikTok` cache + bound `detokenize` closure, lazy `M_tok` (`0 B` HBM), shared OS page-cache `mmap=True` load + target-GPU `bf16` linear/head pre-cast (keeping `smear_proj` in `fp32` so `Part C` `TRITON_CACHE_DIR` pre-warm pointer types `SP_ptr: *fp32` match `score.py` 100%), `torch.inference_mode()` entry inside `_M.logits` (`grad_modes` `0.0` diff across all 4 modes), and `0.0`-ULP chunked `bf16` `lm_head` epilogue.
  - `Part B` (`@sr-66`, `a12_infer_attn.py`): zero-sync `doc_boundaries_infer` & `build_doc_meta_infer`, SM90 Gluon `_fwd_kernel_gl2_infer` (`HD=64` & `HD=128`, `0 B` spill), zero-copy FA3 far-field slice + 2-SFU fused Triton FP32 LSE merge, weakref `PB` `bf16` cache, and idle-rank `TRITON_CACHE_DIR` pre-warm.
  - `Part C` (`@sr-68`, `a12_infer_trunk.py`): packed `bf16` trunk GEMMs (`W_sl`, `W_fl_q`, `W_fl_k`, `W_fl_v`, `W_mlp_gu`) + 7 `fp32`-accumulating Triton inference trunk kernels (`0 B` SM90 spill across all 32 specializations) + idle-rank `TRITON_CACHE_DIR` pre-warm.
  - Benchmark isolation (`bench_a12_score.py`): post-DDP Rank-0 execution after `dist.destroy_process_group()` (`--wall_reserve_s 120.0`), fresh `spec_from_file_location` `model.py` import without `sys.modules` registration, `_GL_STATE` reset + `N=32` worker `stateless_probe`, and 4-shape (`130m`, `300m`, `520m`, `1_2b`) x 4-arm (`Stock`, `+Part A`, `+Part A+B`, `Full A12`) `32,768`-token window latency/HBM/parity suite.
- **Hypothesis & Expected Result**:
  - `Full A12` (`Part A v2 + Part B + Part C`) cuts steady-state `32,768`-token window latency by `~1.6x–2.1x` across all 4 ladder shapes (`130m: ~52 ms -> ~26–29 ms`, plus lifecycle savings across 3 `load_model` calls per worker) while preserving exact math (`bpt_abs_diff_32k <= 1e-3`, `grad_modes == 0.0`, all judge checks `True`) and reducing full 8-GPU Dev `score_seconds` on `parity200` well below the `30.31–31.11 s` baseline (`nanotb/642, 643, 644`) with `dev_bpb_tool_args` inside `[0.5250, 0.5257]`.
- **Submitting now (`Job 3` — 8xH100 Smoke + 4-Shape x 4-Arm `32K` Benchmark)**:
  - Archive: `/workspace/a12_merged_smoke.tar.gz` (`137,904 B`, `24` files)
  - `submission_sha256`: `0d87bdf30e7d55084bf35449a7a271d300ad4c231d1e9e350fac13c5893eda59`
- **Pre-packed next (`Rule 3` — Uninflated 200-step `v1_130m` parity + full 8-GPU Dev `score.py`)**:
  - Archive: `/workspace/a12_merged_parity200.tar.gz` (`137,767 B`, `24` files)
  - `submission_sha256`: `d20d847b9a41f1072f214c77424258ebc78c97a3f4a6a146b2a1793701e71f65`
- **Next step**: Immediately on `Job 3` (`a12_merged_smoke`) completion (`ok=True`), submit `/workspace/a12_merged_parity200.tar.gz` (`Job 4`) to measure full 8-GPU Dev `score_seconds` and 200-step `dev_bpb_tool_args` parity against `nanotb/642, 643, 644`, and report the 4-shape x 4-arm H100 table to `#e365436`.
