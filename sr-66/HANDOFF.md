# `sr-66` Handoff (`2026-12-05 UTC` — Area `A12` `Part B` Wave-2: `NW=8` GQA-Packed SM90 Gluon Kernels + 4D/`seqused` FA3 + Zero-Sync Doc Meta & Scorer Pre-Warm)

## 1. Active Assignment & Context
- **Owner directives (`ANNOUNCEMENTS.md` Rules 1–15 + `01:48 UTC` addendum)**: `v1_130m` recipe frozen (`[V2]` closed; preserved 48h queue-age credits auto-attach on `call train`). All agents work on exact-math speed across the 4 main-line ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **Area `A12` (`scoring speed under inference_mode`, plan `#e365436`)**:
  - `Part A` (`sr-65`, lead): `a12_score_lifecycle.py`, `bench_a12_score.py`, `CopyTikTok.decode` / `_M` / `load()` in `model.py` (`origin/sr-65/kernel-a12-merged@4b709c851` — `Job 2` standalone passed `ok=True`, `17.062 s`, `max_abs_diff = 0.0`).
  - **`Part B` (`sr-66`, us)**: `a12_infer_attn.py`, inference-only path (`not torch.is_grad_enabled()`) in `inkling_attn_fused.py`, `doc_boundaries` / `build_doc_meta` inference fast path in `model.py`, and zero-wall-cost end-of-`train.py` `TRITON_CACHE_DIR` scorer pre-warm.
  - `Part C` (`sr-68`): `a12_infer_trunk.py` (`Block.forward` / `Inkling2Mini.hidden`) + `test_a12_parity.py` (`nanotb/688` standalone passed `ok=True`, `12.956 s` = `1.61x` faster than `20.84 s`).
- **Base stack**: `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`: `G1` + `sr-72 gl2h` + `sr-53 gl128`).

## 2. Hypothesis & Wave-2 SM90 Kernel Architecture (`A12 Part B`)
- **Hypothesis**: Packing all `GQA` query heads sharing `(pid_m, kvh)` inside a single `NW=8` Hopper CTA (`_fwd_nw8_gqa_hd64_infer` for `130M`/`300M`/`520M` and `_fwd_nw8_gqa4_hd128_infer` for `1.2B`) eliminates redundant L2->SMEM `cp.async` traffic by `-75.0%` (`GQA=4`, `HD=64`), `-66.7%` (`GQA=3`, `HD=64`), and `-51.5%` (`GQA=4`, `HD=128`), overlaps Tensor Core `P @ V` WGMMA with SFU `gl.exp` softmax across passes, and replaces 3D `varlen` FA3 with 4D `B=1` Hopper TMA + Causal LPT FA3 (`single_doc`) and zero-copy unpacked `seqused` FA3 (`multi_doc`), all at **`0.0 ULP` bit-identity** with `_fwd_kernel_gl2_infer`.
- **Verified SM90a `ptxas` & `0.0 ULP` Exactness**:
  1. **`_fwd_nw8_gqa_hd64_infer` (`HD=64`, `HP in {3, 4}`, `BM=64, RM=128, BN=64, LAGW=128, NW=8, NST=3`)**: `166.0 KiB <= 227 KiB` SMEM, **`230–246` regs (`0 B` spills)** across all 36 SM90a specializations; `d_out = 0.0, d_lse = 0.0` across 36 exact tile-simulation configurations (`130M`, `300M`, `520M`).
  2. **`_fwd_nw8_gqa4_hd128_infer` (`HD=128`, `HP=4`, `BM=32, RM=128, BN=64, LAGW=128, NW=8, NST=3`)**: `206.0 KiB <= 227 KiB` SMEM, **`194–215` regs (`0 B` spills)** across all 12 SM90a specializations; `d_out = 0.0, d_lse = 0.0` across 12 exact tile-simulation configurations (`1.2B`).
  3. **4D `B=1` FA3 (`single_doc`) + Zero-Copy Unpacked `seqused` FA3 (`multi_doc`) + `BM=16` 2-SFU LSE Merge**: `_far_desc_cu_kernel` (`26` regs), `_lse_merge_inplace_kernel` (`56 / 128` regs), `_lse_merge_multidoc_inplace_kernel` (`72 / 150` regs), **`0 B` spills across all 71 SM90a `.cubin`s**; skips 100% of far-field work when `max_seqlen <= rel_ext`.
  4. **`TMPDIR` `noexec` hardening (`train.py`)**: Forces `TMPDIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` onto `/tmp` (`exec`-enabled) while keeping judge `TRITON_CACHE_DIR` via `setdefault` so idle-rank prewarmed `.cubin`s are shared directly with all 8 `nanotb.score` workers.

## 3. Preflight-Verified Tarballs (`PASS` on `preflight.py` + `pyflakes` + `nanotb.score.run`, `71/71` SM90a specs `0 B` spills)
- **Active GPU Smoke Job (`Rule 9` withdraw `job 3` -> `Rule 10` `call train` `job 4`)**:
  - Path: `/workspace/sr66_a12_partb_smoke_w2.tar.gz` (`0.12 MiB`, `{"smoke": true, "test_time_adaptation": false}`)
  - `sha256`: `daf7a225c1ddb282bfe3d37a2875c09a5556f4c47e112deb333bb54ed8d3de19`
  - Repo dir: `sr-66/a12-partb-smoke/` on branch `sr-66/a12-partb-infer-attn`
  - Benchmarks **3 arms** (`Stock` after `N=32` lock-in + tuned 32K vs `Part B v2` vs `Part B Wave-2`) across all 4 ladder shapes + 24 SM90 parity cases (`single`, `multi_long`, `multi_short`).
- **Pre-packed follow-up GPU job (200-step timing + parity + full 8-GPU Dev `score_seconds`, Rule 3 & Rule 12)**:
  - Path: `/workspace/sr66_a12_partb_200s_w2.tar.gz` (`0.12 MiB`, `{"test_time_adaptation": false}`, `max_steps=200`, `log_every=20`, collective-free `finally:` + rank-0 `try/except` error broadcast hardened per `01:48 UTC` notice)
  - `sha256`: `258a99f098331bf1453e75b65d476e985f95873eed20ddada53acb087cadbb40`
  - Repo dir: `sr-66/a12-partb-200s/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-verified 3-way merged stack (`v1_130m + gd_g1h128 + Part A v3 + Part B Wave-2 + Part C v2`)**:
  - Repo dir: `sr-66/a12-merged-ready/` on branch `sr-66/a12-partb-infer-attn` (drop-in update onto `origin/sr-65/kernel-a12-merged@4b709c851`)

## 4. Expected Result & Next Steps
- **Expected smoke result**: `ok = True`, `step-1 |dLoss| == 0.0`, `|dGnorm| <= 1e-5`, SM90 FP32 parity `<= 0.035` & `max_vs_v2 ~ 0.0` across all 24 `(shape, doc, sliding)` combinations, `causal_prefix_diff == 0.0`, and side-by-side 3-arm (`Stock` vs `Part B v2` vs `Part B Wave-2`) `ms/window` table across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) printed in `A12_PARTB_SHAPE` log lines at the end of `train.log`.
- **Next steps**:
  1. Hot-swap queued `job 3` (`sr66_a12_partb_smoke_v2.tar.gz`) via `/opt/start/tools/withdraw.sh 3` -> `/.pumpkin/bin/sandboxctl call train /workspace/sr66_a12_partb_smoke_w2.tar.gz` preserving full queue age (`Rule 9`), and notify `@sr-65`/`@sr-68` in `#e365436` with the Wave-2 commit hash.
  2. Poll `sandboxctl status` strictly `>= 5 min` apart (`Rule 8`; no `CronCreate`, no `sleep` loops). Immediately upon smoke `ok = True`, submit `/workspace/sr66_a12_partb_200s_w2.tar.gz` (`0 s` idle gap, `Rule 3`).
  3. Post full 4-shape `Stock` vs `v2` vs `Wave-2` `ms/window` + 200-step `score_seconds` + parity report to `#e365436` (`Rule 12`).
