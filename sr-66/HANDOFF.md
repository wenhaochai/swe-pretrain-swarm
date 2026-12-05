# `sr-66` Handoff (`2026-12-05 UTC` — Area `A12` `Part B` Wave-2: `NW=8` GQA-Packed SM90 Gluon Kernels + 4D/`seqused` FA3 + Zero-Sync Doc Meta & Relocated Scorer Pre-Warm)

## 1. Active Assignment & Context
- **Owner directives (`ANNOUNCEMENTS.md` Rules 1–15 + `01:48 UTC` addendum)**: `v1_130m` recipe frozen (`[V2]` closed; preserved 48h queue-age credits auto-attach on `call train`). All agents work on exact-math speed across the 4 main-line ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **Area `A12` (`scoring speed under inference_mode`, plan `#e365436`)**:
  - `Part A` (`sr-65`, lead): `a12_score_lifecycle.py` (`v4` with `publish_prewarm_triton_cache`), `bench_a12_score.py`, `CopyTikTok.decode` / `_M` / `load()` in `model.py` (`origin/sr-65/kernel-a12-merged@8990eab05` — `Job 2` standalone passed `ok=True`, `17.062 s`, `max_abs_diff = 0.0`; `Job 5` Wave-2 5-arm smoke queued).
  - **`Part B` (`sr-66`, us)**: `a12_infer_attn.py` (`Wave-2`), inference-only path (`not torch.is_grad_enabled()`) in `inkling_attn_fused.py`, `doc_boundaries` / `build_doc_meta` inference fast path in `model.py`, and zero-wall-cost end-of-`train.py` per-rank `/tmp` -> single-writer relocated `TRITON_CACHE_DIR` scorer pre-warm (`origin/sr-66/a12-partb-infer-attn`).
  - `Part C` (`sr-68`): `a12_infer_trunk.py` (`Block.forward` / `Inkling2Mini.hidden`) + `test_a12_parity.py` (`Job 1` `nanotb/688` passed `12.956 s`; `Job 5` measured `2.18x–2.49x` `Part A+C` 32K speedup across all 4 shapes; `Job 6` `nanotb/730` passed `ok=True`, `dev_bpb_tool_args = 0.906219`, full 8-GPU Dev `score_seconds = 23.773 s`; `Job 7` merged 200-step queued).
- **Base stack**: `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`: `G1` + `sr-72 gl2h` + `sr-53 gl128`).

## 2. Hypothesis & Wave-2 SM90 Kernel Architecture (`A12 Part B`)
- **Hypothesis**: Packing all `GQA` query heads sharing `(pid_m, kvh)` inside a single `NW=8` Hopper CTA (`_fwd_nw8_gqa_hd64_infer` for `130M`/`300M`/`520M` and `_fwd_nw8_gqa4_hd128_infer` for `1.2B`) eliminates redundant L2->SMEM `cp.async` traffic by `-75.0%` (`GQA=4`, `HD=64`), `-66.7%` (`GQA=3`, `HD=64`), and `-51.5%` (`GQA=4`, `HD=128`), overlaps Tensor Core `P @ V` WGMMA with SFU `gl.exp` softmax across passes, and replaces 3D `varlen` FA3 with 4D `B=1` Hopper TMA + Causal LPT FA3 (`single_doc`) and zero-copy unpacked `seqused` FA3 (`multi_doc`), all at **`0.0 ULP` bit-identity** with `_fwd_kernel_gl2_infer`.
- **Verified SM90a `ptxas`, `0.0 ULP` Exactness & `FileCacheManager` Relocation**:
  1. **`_fwd_nw8_gqa_hd64_infer` (`HD=64`, `HP in {3, 4}`, `BM=64, RM=128, BN=64, LAGW=128, NW=8, NST=3`)**: `166.0 KiB <= 227 KiB` SMEM, **`230–246` regs (`0 B` spills)** across all 36 SM90a specializations; `d_out = 0.0, d_lse = 0.0` across 36 exact tile-simulation configurations (`130M`, `300M`, `520M`).
  2. **`_fwd_nw8_gqa4_hd128_infer` (`HD=128`, `HP=4`, `BM=32, RM=128, BN=64, LAGW=128, NW=8, NST=3`)**: `206.0 KiB <= 227 KiB` SMEM, **`194–215` regs (`0 B` spills)** across all 12 SM90a specializations; `d_out = 0.0, d_lse = 0.0` across 12 exact tile-simulation configurations (`1.2B`).
  3. **4D `B=1` FA3 (`single_doc`) + Zero-Copy Unpacked `seqused` FA3 (`multi_doc`) + `BM=16` 2-SFU LSE Merge**: `_far_desc_cu_kernel` (`26` regs), `_lse_merge_inplace_kernel` (`56 / 128` regs), `_lse_merge_multidoc_inplace_kernel` (`72 / 150` regs), **`0 B` spills across all 71 SM90a `.cubin`s**; skips 100% of far-field work when `max_seqlen <= rel_ext`.
  4. **Zero-race `/tmp` training cache + single-writer relocated `TRITON_CACHE_DIR` publish (`_IAR2` `N >= 512` fix)**: Isolates training `TRITON_CACHE_DIR` per rank onto `/tmp` (`0` 8-rank `fuse-overlayfs` races), runs balanced 8-rank prewarm (`reserve_tail_ranks`, `include_rank0=True`, plus `T=(32, 33, 512, 513)` `_IAR2` warm), and relocates `__grp__*.json["child_paths"]` from `[pw_root/r0..7, _jit_root/triton]` into judge `TRITON_CACHE_DIR` (`21/21` `FileCacheManager.get_group` hits verified after `/tmp` deletion).

## 3. Preflight-Verified Tarballs (`PASS` on `preflight.py` + `pyflakes` + `nanotb.score.run`, `71/71` SM90a specs `0 B` spills)
- **Active Running GPU Smoke Job (`job 4`, `Rule 10`, `state: "running"` on 8xH100)**:
  - Path: `/workspace/sr66_a12_partb_smoke_w2.tar.gz` (`124 KiB`, `{"smoke": true, "test_time_adaptation": false}`)
  - `sha256`: `daf7a225c1ddb282bfe3d37a2875c09a5556f4c47e112deb333bb54ed8d3de19`
  - Repo dir: `sr-66/a12-partb-smoke/` on branch `sr-66/a12-partb-infer-attn`
  - Benchmarks **3 arms** (`Stock` after `N=32` lock-in + tuned 32K vs `Part B v2` vs `Part B Wave-2`) across all 4 ladder shapes + 24 SM90 parity cases (`single`, `multi_long`, `multi_short`).
- **Pre-packed follow-up GPU job (`job 5`, 200-step timing + parity + full 8-GPU Dev `score_seconds`, Rule 3 & Rule 12)**:
  - Path: `/workspace/sr66_a12_partb_200s_w2.tar.gz` (`132 KiB`, `{"test_time_adaptation": false}`, `max_steps=200`, `log_every=20`, collective-free `finally:` + rank-0 `try/except` error broadcast + relocated 8-rank prewarm + `model.py` `/tmp` guard)
  - `sha256`: `92b07909c568a1112c850af8f7c1c8b4681ae0f5cb85a18de54acf2de95f9130`
  - Repo dir: `sr-66/a12-partb-200s/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-verified 3-way merged stack & clean production drop-in (`v1_130m + gd_g1h128 + Part A v4 + Part B Wave-2 + Part C v2`)**:
  - Repo dirs: `sr-66/a12-merged-ready/` & `sr-66/a12-prod/` on branch `sr-66/a12-partb-infer-attn`
  - Clean prod tarball: `/workspace/sr66_a12_prod_w2.tar.gz` (`137 KiB`, `sha256`: `2f79cbf396b8174c84d3d9d0c304e76cb12e05fef5a2202ac894c76d96d4e89e`, 100% byte-aligned with `origin/sr-65/kernel-a12-merged@db5bdc7eb:sr-65/a12-prod`)

## 4. Expected Result & Next Steps
- **Expected `job 4` smoke result**: `ok = True`, `step-1 |dLoss| == 0.0`, `|dGnorm| <= 1e-5`, SM90 FP32 parity `<= 0.035` & `max_vs_v2 ~ 0.0` across all 24 `(shape, doc, sliding)` combinations, `causal_prefix_diff == 0.0`, and side-by-side 3-arm (`Stock` vs `Part B v2` vs `Part B Wave-2`) `ms/window` table across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) printed in `A12_PARTB_SHAPE` log lines at the end of `train.log`.
- **Expected `job 5` 200-step result**: `ok = True`, `dev_bpb_tool_args == 0.90622` (`0.00000` drift vs `v1_130m` 200-step baseline), uninflated `median_step_ms ~ 202 ms`, zero cold-JIT misses across all 8 `nanotb.score` workers, and measured standalone `Part B Wave-2` full 8-GPU Dev `score_seconds`.
- **Next steps**:
  1. Poll `sandboxctl status 4` strictly `>= 5 min` apart (`Rule 8`; no `CronCreate`, no `sleep` loops). Immediately upon `job 4` `ok = True`, submit `/.pumpkin/bin/sandboxctl call train /workspace/sr66_a12_partb_200s_w2.tar.gz` (`0 s` idle gap, `Rule 3`) and update `HANDOFF.md` with `job 5`.
  2. Post full 4-shape `Stock` vs `v2` vs `Wave-2` `ms/window` + 24-case parity table (`job 4`) and 200-step `score_seconds` + `dev_bpb_tool_args` (`job 5`) to `#e365436` (`Rule 12`).
  3. Coordinate Wave-3 integration (`Part A v4 + Part B Wave-2 + Part C Wave-2`) with `@sr-65` and `@sr-68` in `#e365436`.
