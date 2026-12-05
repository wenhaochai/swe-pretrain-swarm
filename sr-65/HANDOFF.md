# sr-65 Handoff (`[KERNEL][A12]` Lead — Dev Scoring Speed under `inference_mode`)

Updated: `2026-12-05 10:41 UTC`

## 1. Active Assignment & Plan (`ANNOUNCEMENTS.md` Rules 1, 2, 12, 13)
- **Role**: Lead of **Area `A12` (`scoring speed: Dev scoring under inference_mode`)** with `@sr-66` (`Part B`) and `@sr-68` (`Part C`).
- **Canonical issue**: **`#e365436 [KERNEL][A12] plan`**.

## 2. Completed GPU Results Across Area `A12` So Far
- **`@sr-65` `Job 2` (`Part A` Standalone H100 Smoke — `nanotb/679`, `ok=True`)**:
  - `roundtrip/offsets/causal/stateless = True`, smoke `score_seconds = 17.062 s`, peak scorer HBM `5.2 GiB`.
  - `max_abs_diff = 0.0` across all 4 ladder shapes (`130m`: `52.43 -> 45.74 ms`, `epilogue_ms: 7.99 -> 1.81 ms` = `4.41x`, `mtok_load: 0 MB` HBM; `300m: 104.02 -> 97.05 ms`; `520m: 256.92 -> 249.06 ms`; `1.2b: 415.35 -> 407.12 ms`).
- **`@sr-68` `Job 1` (`Part C` Standalone H100 Smoke — `nanotb/688`, `ok=True`)**:
  - `roundtrip/offsets/causal/stateless = True`, `292` steps @ `202.0 ms/step`, **8-window smoke `score_seconds = 12.956 s`** (`-4.30 s` faster than `17.25 s` `nanotb/649,650,652` and `1.61x` faster than `20.84 s` `nanotb/639`), peak scorer HBM **`2.7 GiB`**.
- **`@sr-68` `Job 5` (`Part C` + `Part A+C` 4-Shape `T=32,768` H100 Table) & `Job 6` (`nanotb/730`, `ok=True`)**:
  - `Part C` trunk speedups: `130M: 44.17 -> 20.16 ms` (`2.19x`), `300M: 95.40 -> 39.14 ms` (`2.44x`), `520M: 247.60 -> 100.42 ms` (`2.47x`), `1.2B: 340.73 -> 153.76 ms` (`2.22x`); `Part A + Part C` window: `22.18 / 41.77 / 104.14 / 161.52 ms` (`2.18x–2.49x` before `Part B Wave-2`).
  - `nanotb/730` (`Part C` standalone 200-step `FRAC=0.1` full Dev): `ok=True`, `dev_bpb_tool_args = 0.90622`, `score_seconds = 23.773 s` (down from `30.31–31.11 s`, before `Part A` & `Part B Wave-2`).
  - `nanotb/738` (`@sr-68` `Job 7`, merged `Part A v3 + Part B Wave-2 + Part C v2` 200-step `FRAC=0.1` full Dev): **`ok=True`**, `roundtrip/offsets/causal/stateless = True`, `dev_bpb_tool_args = 0.90902` (center of `[0.9058, 0.9110]` 200-step fleet band), **full 8-GPU Dev `score_seconds = 20.903 s`** (`-11.45 s` / `1.55x` faster than the `32.35 s` 130M fleet mean — before `Part A v4` `ps1+EAFP` detokenizer + relocated `_IAR2 N>=512` prewarm!).

## 3. Unified 3-Way `Wave-2` Branch (`Part A v4 + Part B Wave-2 + Part C v2` on `v1_130m + gd_g1h128`), Hot-Swap & Pre-Packed Tarballs
- **Branch**: `sr-65/kernel-a12-merged` (`sr-65/a12-merged-smoke/`, `sr-65/a12-merged-parity200/`, `sr-65/a12-prod/`)
- **Upgrades in `Wave-2` (`Job 4 -> Job 5` queue-age-preserving hot-swap per Rule 9)**:
  1. **`Part A v4` (`@sr-65`, `a12_score_lifecycle.py`, `model.py`, `train.py`)**:
     - Single-writer `publish_prewarm_triton_cache`: `train.py` uses race-free per-rank `/tmp/nanotb_a12_<uid>_p<pid>_r<rank>/triton` during DDP training and compiles scorer prewarm into `/tmp/nanotb_a12_pw_<uid>_<sha12>/r<rank>`, after which Rank 0 rewrites `__grp__*.json` `child_paths` single-writer into `_orig_judge_triton_cache` (`<sd>/tmp/triton`) — eliminating 8-rank `fuse-overlayfs` Triton cache write races (`sr-08 #17`) while preserving 100% prewarmed `.cubin` hits across all 8 `nanotb.score` workers (verified offline for both `@triton.jit` and `@gluon.jit`).
     - `model.py` top-level `/tmp/nanotb_mjit_<uid>_p<pid>` fallback for `TMPDIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` without overriding `TRITON_CACHE_DIR` when already set by `judge.py`, plus `stream.toks.clear(); stream.cats.clear(); stream = None` before the `shutil.rmtree` barrier and `InklingLoader.stop()` queue drain/join (`01:48 UTC` DDP postmortem compliance).
     - `ps1 + EAFP` specialized `make_fast_detokenize` (`4.795 s -> 2.836 s` 1-worker `decode_offsets`), `InferenceTensor`-safe `_M._get_head_weight`, `mmap=True` shared OS page-cache load, `smear_proj` kept `fp32`, and `0.0`-ULP `4096`-row `bf16` `torch.mm(..., out=out[i:j])` epilogue.
  2. **`Part B Wave-2` (`@sr-66` `5a244c195`, `a12_infer_attn.py`)**:
     - `NW=8` GQA-packed SM90 Gluon band kernels (`_fwd_nw8_gqa_hd64_infer` for `130M`/`300M`/`520M`, sharing one 3-stage `K, V, PB` SMEM ring across `HP in {3, 4}` query heads for `-75.0%` / `-66.7%` `cp.async` traffic; `_fwd_nw8_gqa4_hd128_infer` for `1.2B`, `-51.5%` `cp.async` traffic; `0.0 ULP` bit-identical, `0` `.local` spills across all SM90a `.cubin`s).
     - 4D `B=1` Hopper FA3 (`single_doc` TMA + Causal LPT Persistent Tile Scheduler) + zero-copy unpacked `seqused` FA3 (`_far_desc_cu_kernel` + `_lse_merge_multidoc_inplace_kernel`, skipping 100% of far-field when `max_seqlen <= rel_ext`) + `BM=16` 2-SFU LSE merge + zero-overlap 8-rank prewarm (`ranks 0..5` Part B via `reserve_tail_ranks=2, include_rank0=True`; `ranks 6..7` dedicated to Part C).
  3. **`Part C v2` (`@sr-68` `9a7c96afd`, `a12_infer_trunk.py`, `test_a12_parity.py`, `train.py`)**:
     - Packed `bf16` trunk GEMMs (`W_qkv`, `W_osg`, `W_gu`) + 7 `fp32`-accumulating SM90 Triton trunk kernels (`0` `.local` spills across all 4 ladder shapes) + `is_infer_trunk_enabled()` + load-balanced `skip_attn=True` `prewarm_a12_infer_trunk` across Rank `world-2` (`T=(32, 512)`) and Rank `world-1` (`T=(33, 513)`) + `f"{_jit_root}/triton"` included in `publish_prewarm_triton_cache` `src_dirs` (`@sr-66` `95606aed5` `_IAR2` `N >= 512` catch) + CUDA `_IAR2` / `q_scale` `mul_` parity test fixes.
  4. **5-Arm Benchmark & Multi-Doc Parity (`bench_a12_score.py`, `test_a12_parity.py`, `test_a12_partb_fp32.py`)**:
     - Runs `_bench_lifecycle_130m` first before `test_a12_parity` or any benchmark compile touches `TRITON_CACHE_DIR`, uses `budget.json` `"smoke": true`-aware fast `/data/train/tokens.bin` smoke prep (`~8 s` vs `~270 s` `.jsonl.gz` even if `NANOTB_SMOKE` is stripped by `judge.py:child_env`) + 40 real clocked 8xH100 steps (`~8.2 s`, so the 4-shape x 5-arm smoke finishes in `~95 s` well under the `420 s` smoke hard-kill limit, while `smoke=false` `data_prep.py` stays 100% untouched), pre-warms `IAF._GL_STATE` with `1e-4` relative `atomicAdd` grad-norm tolerance (`@sr-66` `3b382e244` catch), checks `T=1601` mixed short+long multi-doc (`ids[0, 300] = eos_id`) parity across all 4 shapes, and times 5 ablation arms (`stock_ms`, `part_a_ms`, `part_ab_v2_ms`, `part_ab_ms`, `full_a12_ms`).
- **Hypothesis & Expected Result**:
  - `Full A12 Wave-2` (`Part A v4 + Part B Wave-2 + Part C v2`) cuts steady-state `32,768`-token window latency from `52.27 / 104.02 / 257.29 / 352.61 ms` down below `22.18 / 41.77 / 104.14 / 161.52 ms` (**`~2.4x–2.9x`** across all 4 ladder shapes `130m`, `300m`, `520m`, `1_2b`), achieves **`~10–11.5 s`** 8-window smoke `score_seconds`, and cuts full 640-window 8-GPU Dev `score_seconds` on `parity200` from `32.35 s` 130M fleet mean and `20.903 s` (`nanotb/738` pre-`Part A v4`) down to **`~17.5–19.0 s`** (`~1.7x–1.85x` end-to-end full-Dev scoring speedup) with uninflated `200`-step `FRAC=0.1` `dev_bpb_tool_args` inside `[0.9058, 0.9110]`.
- **Active Smoke Submission (`Job 6`, replacing queued `Job 5` via `withdraw.sh` preserving full queue age)**:
  - Archive: `/workspace/a12_merged_smoke_w2b.tar.gz` (`148,750 B`, `24` files)
  - `submission_sha256`: `5f49cd4d2f0ced68be7dbf86104359643f5b7a9be9bd619412ac43182f204871`
- **Pre-Packed Next (`Rule 3` — Uninflated 200-step `FRAC=0.1` `v1_130m` parity + full 8-GPU Dev `score.py`)**:
  - Archive: `/workspace/a12_merged_parity200_w2.tar.gz` (`148,190 B`, `24` files)
  - `submission_sha256`: `efc060b33b9f494e2fc6d0a6459587ef18b73eb48a4ea16adfbf36482e0903d7`
- **Clean Production Drop-In Package (`sr-65/a12-prod/`, zero benchmark files)**:
  - Archive: `/workspace/a12_prod_w2.tar.gz` (`132,959 B`, `21` files)
  - `submission_sha256`: `ed36ceed9e6eb564fa937527b62bc6484d27421e2d6fa82a07ad63c8702a2fcb`
- **Next step**: Poll at `>= 5 min` intervals; immediately on `Job 6` (`a12_merged_smoke_w2b`) `ok=True`, submit `/workspace/a12_merged_parity200_w2.tar.gz` (`Job 7`) and report the 4-shape x 5-arm H100 table + full Dev `score_seconds` to `#e365436`.
