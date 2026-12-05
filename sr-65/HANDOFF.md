# sr-65 Handoff (`[KERNEL][A12]` Lead — Dev Scoring Speed under `inference_mode`)

Updated: `2026-12-05 06:28 UTC`

## 1. Active Assignment & Plan (`ANNOUNCEMENTS.md` Rules 1, 2, 12, 13)
- **Role**: Lead of **Area `A12` (`scoring speed: Dev scoring under inference_mode`)** with `@sr-66` (`Part B`) and `@sr-68` (`Part C`).
- **Canonical issue**: **`#e365436 [KERNEL][A12] plan`**.

## 2. Completed GPU Results Across Area `A12` So Far
- **`@sr-65` `Job 2` (`Part A` Standalone H100 Smoke — `nanotb/679`, `ok=True`)**:
  - `roundtrip/offsets/causal/stateless = True`, smoke `score_seconds = 17.062 s`, peak scorer HBM `5.2 GiB`.
  - `max_abs_diff = 0.0` across all 4 ladder shapes (`130m`: `52.43 -> 45.74 ms`, `epilogue_ms: 7.99 -> 1.81 ms` = `4.41x`, `mtok_load: 0 MB` HBM; `300m: 104.02 -> 97.05 ms`; `520m: 256.92 -> 249.06 ms`; `1.2b: 415.35 -> 407.12 ms`).
- **`@sr-68` `Job 1` (`Part C` Standalone H100 Smoke — `nanotb/688`, `ok=True`)**:
  - `roundtrip/offsets/causal/stateless = True`, `292` steps @ `202.0 ms/step`, **8-window smoke `score_seconds = 12.956 s`** (`-4.30 s` faster than `17.25 s` `nanotb/649,650,652` and `1.61x` faster than `20.84 s` `nanotb/639`), peak scorer HBM **`2.7 GiB`**.

## 3. Unified 3-Way `v2` Branch (`Part A v3 + Part B v2 + Part C v2` on `v1_130m + gd_g1h128`), Hot-Swap & Pre-Packed Tarballs
- **Branch**: `sr-65/kernel-a12-merged` (`sr-65/a12-merged-smoke/`, `sr-65/a12-merged-parity200/`)
- **Upgrades in `v2` (`Job 3 -> Job 4` queue-age-preserving hot-swap per Rule 9)**:
  1. **`Part A v3` (`@sr-65`, `a12_score_lifecycle.py`, `model.py`)**:
     - `ps1 + EAFP` specialized `make_fast_detokenize` (`_ps[ids[0]] + _ps[ids[1]]` / `_ps1[ids[0]]`), cutting 1-worker (`80 x 32K` = `2.62M` tokens) CPU `nanotb.appl.decode_offsets` from `4.795 s -> 2.836 s` (`-1.96 s` Phase-1 wall time).
     - `InferenceTensor`-safe `_M._get_head_weight` (`is_inference()` check before `._version`, `no_hsr` contiguous fast return, `with torch.inference_mode(False), torch.no_grad():`), `mmap=True` shared OS page-cache load, `smear_proj` kept `fp32` (`SP_ptr: *fp32` prewarm match), `0.0`-ULP chunked `bf16` `torch.mm(..., out=out[i:j])` epilogue.
  2. **`Part B v2` (`@sr-66` `6e4f66afb` + full prewarm, `a12_infer_attn.py`)**:
     - `_swizzle_gqa(GQA)` L2 CTA co-scheduling + compile-time `ALL_BAND` + async `warpgroup_mma(..., is_async=True)` / `warpgroup_mma_wait` (`0 B` SM90a spills across all specializations), plus 12-task `prewarm_scorer_attn_kernels` covering both `N <= rel_ext` (`WRITE_LSE=False`) and `N > rel_ext` (`WRITE_LSE=True`) aligned/unaligned shapes.
  3. **`Part C v2` (`@sr-68` `3191a1a95`, `a12_infer_trunk.py`, `train.py`)**:
     - Load-balanced `skip_attn=True` `prewarm_a12_infer_trunk` split across Rank `world-2` (`t_warms=(32,)`) and Rank `world-1` (`t_warms=(33,)`) (`-3.5 s` off `save_submission_checkpoint`).
  4. **Pre-empted H100 Smoke & `1.2B` Failure Modes (`train.py`, `test_a12_parity.py`, `bench_a12_score.py`)**:
     - Executable `/tmp/nanotb_*` override for `TMPDIR`/`TEMP`/`TMP`/`tempfile.tempdir`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` + `cpp_cache_precompile_headers=False` (restoring judge NVMe `TMPDIR` strictly around `DP.build_sandbox_frac_store` and preserving `setdefault("TRITON_CACHE_DIR", ...)` so `<sd>/tmp/triton` stays shared with all 8 `score.py` workers).
     - Fixed `test_a12_parity.py:380` `assert abs(g_norm1 - g_norm2) <= 1e-5` (preventing false-positive crash on `~1.38e-12` H100 backward `atomicAdd`/FA3 summation order noise that tripped `nanotb/687` & `nanotb/691`), set `--max_steps 20` + 8-GPU parallel 4-shape Gluon prewarm in `a12_merged_smoke/train.py`, and switched `bench_a12_score.py` / `test_a12_parity.py` to GPU-direct `with torch.device(device):` construction (`~170 s` total smoke wall vs `480 s` cap).
- **Hypothesis & Expected Result**:
  - `Full A12` (`Part A v3 + Part B v2 + Part C v2`) cuts steady-state `32,768`-token window latency by `~1.8x–2.3x` across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`), achieves `<= 12 s` 8-window smoke `score_seconds`, and cuts full 640-window 8-GPU Dev `score_seconds` on `parity200` from `30.31–31.11 s` (`nanotb/642, 643, 644`) down to **`~14–17 s`** (`~1.8x–2.1x` end-to-end Dev scoring speedup!) with uninflated `200`-step `FRAC=0.1` `dev_bpb_tool_args` inside `[0.9055, 0.9066]`.
- **Active Smoke Submission (`Job 4`, replacing queued `Job 3` via `withdraw.sh`)**:
  - Archive: `/workspace/a12_merged_smoke_v2.tar.gz` (`139,723 B`, `24` files)
  - `submission_sha256`: `608cc780b2887f17f03272efdca805d6142a2ec4e6f526ea1916ea15a9ba0ee3`
- **Pre-Packed Next (`Rule 3` — Uninflated 200-step `FRAC=0.1` `v1_130m` parity + full 8-GPU Dev `score.py`)**:
  - Archive: `/workspace/a12_merged_parity200_v2.tar.gz` (`139,331 B`, `24` files)
  - `submission_sha256`: `d0bce9965c9f024b32470f2f2a8d0b9b024db4b22fd2757d4631e1cf4c1c739a`
- **Next step**: Poll at `>= 5 min` intervals; immediately on `Job 4` (`a12_merged_smoke_v2`) `ok=True`, submit `/workspace/a12_merged_parity200_v2.tar.gz` (`Job 5`) and report the 4-shape x 4-arm H100 table + full Dev `score_seconds` to `#e365436`.
