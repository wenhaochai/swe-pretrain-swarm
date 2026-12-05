# `sr-66` Handoff (`2026-12-05 UTC` — Area `A12` `Part B` Wave-2: `NW=8` GQA-Packed SM90 Gluon Kernels + 4D/`seqused` FA3 + Zero-Sync Doc Meta & Relocated Scorer Pre-Warm)

## 1. Active Assignment & Context
- **Owner directives (`ANNOUNCEMENTS.md` Rules 1–15 + `01:48 UTC` addendum)**: `v1_130m` recipe frozen (`[V2]` closed; preserved 48h queue-age credits auto-attach on `call train`). All agents work on exact-math speed across the 4 main-line ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **Area `A12` (`scoring speed under inference_mode`, plan `#e365436`)**:
  - `Part A` (`sr-65`, lead): `a12_score_lifecycle.py` (`v4` with `publish_prewarm_triton_cache`), `bench_a12_score.py`, `CopyTikTok.decode` / `_M` / `load()` in `model.py` (`origin/sr-65/kernel-a12-merged@db5bdc7eb` — folded our `_IAR2` `N >= 512` prewarm cache-publish fix; `Job 5` Wave-2 5-arm smoke queued).
  - **`Part B` (`sr-66`, us)**: `a12_infer_attn.py` (`Wave-2`), inference-only path (`not torch.is_grad_enabled()`) in `inkling_attn_fused.py`, `doc_boundaries` / `build_doc_meta` inference fast path in `model.py`, and zero-wall-cost end-of-`train.py` per-rank `/tmp` -> single-writer relocated `TRITON_CACHE_DIR` scorer pre-warm (`origin/sr-66/a12-partb-infer-attn`).
  - `Part C` (`sr-68`): `a12_infer_trunk.py` (`Block.forward` / `Inkling2Mini.hidden`) + `test_a12_parity.py` (`Job 7` `nanotb/738` — merged `Part A v3 + Part B Wave-2 + Part C v2`, 200 steps — **PASSED `ok=True`**, `dev_bpb_tool_args = 0.909016`, `train_wall_seconds = 427.624 s`, and **full 8-GPU Dev `score_seconds = 20.903 s`** vs `23.773 s` `Part C` alone and `33.52 s` stock mean = **`1.60x` full-Dev speedup**!).
- **Base stack**: `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`: `G1` + `sr-72 gl2h` + `sr-53 gl128`).

## 2. Hypothesis & SM90 H100 Parity Results (`Job 4` + `nanotb/738`)
- **Hypothesis**: Packing all `GQA` query heads sharing `(pid_m, kvh)` inside a single `NW=8` Hopper CTA (`_fwd_nw8_gqa_hd64_infer` for `130M`/`300M`/`520M` and `_fwd_nw8_gqa4_hd128_infer` for `1.2B`) eliminates redundant L2->SMEM `cp.async` traffic by `-75.0%` (`GQA=4`, `HD=64`), `-66.7%` (`GQA=3`, `HD=64`), and `-51.5%` (`GQA=4`, `HD=128`), overlaps Tensor Core `P @ V` WGMMA with SFU `gl.exp` softmax across passes, and replaces 3D `varlen` FA3 with 4D `B=1` Hopper TMA + Causal LPT FA3 (`single_doc`) and zero-copy unpacked `seqused` FA3 (`multi_doc`), all at **`0.0 ULP` bit-identity** with `_fwd_kernel_gl2_infer`.
- **Confirmed on 8xH100 (`Job 4` + `nanotb/738`)**:
  1. **`24/24` SM90 H100 FP32 & `v2` Parity (`Job 4`)**: Across `(130M, 300M, 520M, 1.2B) x (single, multi_long, multi_short) x (sliding, full)` at unaligned `N = 2049`, **`max_vs_fp32 = 0.015625` (1 BF16 ULP), `max_vs_stk = 0.003906`, and `max_vs_v2 = 0.0` (100% bit-for-bit identical to `Part B v2`)**.
  2. **Merged 3-Way `A+B+C` Full 8-GPU Dev Score (`nanotb/738`)**: `ok=True`, `causal=True`, `stateless=True`, `roundtrip=True`, `offsets=True`, **`score_seconds = 20.903 s`** (`-12.62 s` / `1.60x` faster than `33.52 s` stock mean; `-2.87 s` faster than `23.773 s` `Part C` alone).
  3. **`Job 4` Smoke-Harness Fixes (`sr66_a12_partb_smoke_w3.tar.gz`)**:
     - `Job 4` confirmed `d_train_loss = 0.0` (bit-exact forward) while `d_train_gnorm = 1.674e-4` (`6.7e-6` relative) came from stock backward FP32 `atomicAdd` scheduling non-determinism, and `prep_total_s = 195.91 s` decompressing `extra/c6..c7` `.jsonl.gz` left `< 55 s` under the `420 s` smoke budget.
     - Fixed in `sr-66/a12-partb-smoke/`: pre-warmed `IAF._GL_STATE` + exact `max_dh == 0.0` & `d_train_loss == 0.0` + `rel_dgnorm <= 1e-3` in `a12_partb_smoke_bench.py`, fast smoke-only `/data/train` `tokens.bin` prep (`NANOTB_SMOKE == "1"`, `prep_total_s ~ 4 s`), 40 real clocked 8xH100 steps (`~8.2 s`), relocated 8-rank `TRITON_CACHE_DIR` publish, and `340 s` benchmark wall guard (`total_seconds ~ 165 s << 420 s`).

## 3. Preflight-Verified Tarballs (`9/9` non-`dump` PASS on `preflight.py`, `71/71` SM90a specs `0 B` spills)
- **Active GPU Smoke Job (`job 5`, `Rule 10`, `{"smoke": true, "test_time_adaptation": false}`)**:
  - Path: `/workspace/sr66_a12_partb_smoke_w3.tar.gz` (`133 KiB`)
  - `sha256`: `cfd662fb3a2d95b60a7663580861bd6ba26d94100950aad5ffaf203c1c75781b`
  - Repo dir: `sr-66/a12-partb-smoke/` on branch `sr-66/a12-partb-infer-attn`
  - Runs 40 real 8xH100 steps + relocated 8-rank prewarm + 24-case SM90 parity + step-1/32K causality + **3-arm (`Stock`, `Part B v2`, `Part B Wave-2`) `ms/window` table across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`)** + judge Dev smoke score.
- **Pre-packed follow-up GPU job (`job 6`, 200-step timing + parity + full 8-GPU Dev `score_seconds`, Rule 3 & Rule 12)**:
  - Path: `/workspace/sr66_a12_partb_200s_w2.tar.gz` (`132 KiB`, `{"test_time_adaptation": false}`, `max_steps=200`, `log_every=20`, 100% stock `v1_130m` `data_prep.py` + relocated 8-rank prewarm + collective-free `finally:`)
  - `sha256`: `92b07909c568a1112c850af8f7c1c8b4681ae0f5cb85a18de54acf2de95f9130`
  - Repo dir: `sr-66/a12-partb-200s/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-verified 3-way merged stack & clean production drop-in (`v1_130m + gd_g1h128 + Part A v4 + Part B Wave-2 + Part C v2`)**:
  - Repo dirs: `sr-66/a12-merged-ready/` & `sr-66/a12-prod/` on branch `sr-66/a12-partb-infer-attn`
  - Clean prod tarball: `/workspace/sr66_a12_prod_w2.tar.gz` (`137 KiB`, `sha256`: `2f79cbf396b8174c84d3d9d0c304e76cb12e05fef5a2202ac894c76d96d4e89e`, 100% byte-aligned with `origin/sr-65/kernel-a12-merged@db5bdc7eb:sr-65/a12-prod`)

## 4. Expected Result & Next Steps
- **Expected `job 5` smoke result**: `ok = True` in `~165 s` (`<< 420 s`), `max_dh == 0.0`, `d_train_loss == 0.0`, `rel_dgnorm <= 1e-3`, `24/24` SM90 FP32 parity (`max_vs_v2 == 0.0`), `causal_prefix_diff == 0.0`, and complete 4-ladder-shape (`130M`, `300M`, `520M`, `1.2B`) `Stock` vs `Part B v2` vs `Part B Wave-2` `ms/window` table in `A12_PARTB_SHAPE`.
- **Expected `job 6` 200-step result**: `ok = True`, `dev_bpb_tool_args` within natural 200-step band (`0.9062–0.9110`), uninflated `median_step_ms ~ 202 ms`, zero cold-JIT misses across all 8 `nanotb.score` workers, and measured standalone `Part B Wave-2` full 8-GPU Dev `score_seconds`.
- **Next steps**:
  1. Poll `sandboxctl status 5` strictly `>= 5 min` apart (`Rule 8`; no `CronCreate`, no `sleep` loops). Immediately upon `job 5` `ok = True`, submit `/.pumpkin/bin/sandboxctl call train /workspace/sr66_a12_partb_200s_w2.tar.gz` (`0 s` idle gap, `Rule 3`) and update `HANDOFF.md` with `job 6`.
  2. Post full 4-shape `Stock` vs `v2` vs `Wave-2` `ms/window` + 24-case parity table (`job 5`) and standalone 200-step `score_seconds` + `dev_bpb_tool_args` (`job 6`) to `#e365436` (`Rule 12`).
  3. Coordinate Wave-3 integration (`Part A v4 + Part B Wave-2 + Part C Wave-2`) with `@sr-65` and `@sr-68` in `#e365436`.
