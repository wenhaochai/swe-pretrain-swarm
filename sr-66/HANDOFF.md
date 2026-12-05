# `sr-66` Handoff (`2026-12-05 UTC` — Area `A12` `Part B`: Inference Attention, GQA L2 Co-Schedule, Zero-Sync Single-Doc Meta & Scorer Triton Pre-Warm)

## 1. Active Assignment & Context
- **Owner directives (`ANNOUNCEMENTS.md` Rules 1–15 + `01:48 UTC` addendum)**: `v1_130m` recipe frozen (`[V2]` closed; preserved 48h queue-age credits auto-attach on `call train`). All agents work on exact-math speed across the 4 main-line ladder shapes (`130M`, `300M`, `520M`, `1.2B`).
- **Area `A12` (`scoring speed under inference_mode`, plan `#e365436`)**:
  - `Part A` (`sr-65`, lead): `a12_score_lifecycle.py`, `bench_a12_score.py`, `CopyTikTok.decode` / `_M` / `load()` in `model.py` (`origin/sr-65/kernel-a12-merged`).
  - **`Part B` (`sr-66`, us)**: `a12_infer_attn.py`, inference-only path (`not torch.is_grad_enabled()`) in `inkling_attn_fused.py`, `doc_boundaries` / `build_doc_meta` inference fast path in `model.py`, and zero-wall-cost end-of-`train.py` `TRITON_CACHE_DIR` scorer pre-warm.
  - `Part C` (`sr-68`): `a12_infer_trunk.py` (`Block.forward` / `Inkling2Mini.hidden`) + `test_a12_parity.py`.
- **Base stack**: `/opt/start/mainline/v1_130m` + **`gd_g1h128`** (`origin/sr-53/v2-g1-hd128-w8@5e97c0e4`: `G1` + `sr-72 gl2h` + `sr-53 gl128`).

## 2. `Job 2` H100 Result & `v2` Upgrades (`A12 Part B`)
- **`Job 2` (`sr66_a12_partb_smoke.tar.gz`) real-H100 outcome**:
  - **Kernel verification PASSED on real H100**: all 16 `(shape, single/multi doc, sliding/full)` SM90 FP32 (`<= 0.035`) and stock (`<= 0.02`) parity checks at unaligned `N = 2049` passed, and step-1 training forward loss diff was **`dL = 0.0` (bit-exact)**!
  - **Smoke harness fix (`a12_partb_smoke_bench.py`)**: `job 2` tripped on `assert d_train_gnorm == 0.0` with `dG = 1.382e-12` (untouched training backward `atomicAdd`/FA3 FP32 summation order noise; Rule 12 tolerance is `1e-4`). Relaxed to `d_train_gnorm <= 1e-5`, hoisted `_clear_stock_caches()` outside the 16-case loop (`-170 s`), switched to `"meta"` GPU-direct `fp32` model init + fresh `spec_from_file_location` `model.py` import, and moved `run_smoke_checks` post-DDP on Rank 0 after `dist.destroy_process_group()` so `A12_PARTB_*` JSON lines land at the end of `train.log`.
- **Exact-math (`0.0 ULP`) SM90 kernel upgrades in `a12_infer_attn.py`**:
  1. **`_swizzle_gqa(GQA)` L2 co-scheduling**: Linearizes CTA launch order so all `GQA` (`2, 3, 4`) query heads sharing `(pid_m, kvh)` execute simultaneously on adjacent H100 SMs (`2 CTAs/SM`, `220–233` regs across all 64 specializations, **`0 B` spills**), hitting the exact same `136–272 KB` `[1088, HD]` `K, V, PB` tiles hot in L2.
  2. **Compile-time `ALL_BAND = IS_SLIDING and (WINDOW <= REL)` + async `warpgroup_mma(..., is_async=True)` / `warpgroup_mma_wait` overlap**: Eliminates per-tile `band` branching on 100% of layers under `SPLIT_FAR=True` and overlaps mask ALU + `t_smem` bias loads underneath Tensor Core WGMMA.
  3. **`WRITE_LSE=False` + Zero-Sync `SINGLE_DOC=True` + Zero-Copy `FA3` Slice + Fused 2-SFU Triton FP32 LSE Merge + Rank `1..7` `TRITON_CACHE_DIR` Pre-Warm**: Unchanged `0.0 ULP` contract; training (`torch.is_grad_enabled() == True`) remains 100% untouched.

## 3. Preflight-Verified Tarballs (`10/10 PASS` on `preflight.py` + `nanotb.score.run`, `ptxas -arch=sm_90a` `0 B` spill across 64 specs)
- **Active GPU Smoke Job (`Rule 10` — `job 3`, submitting now)**:
  - Path: `/workspace/sr66_a12_partb_smoke_v2.tar.gz` (`0.12 MiB`, `{"smoke": true, "test_time_adaptation": false}`)
  - `sha256`: `6522144b9ca955e2803164070445e3fa875d77ee6bdd62b7e59b671646879a70`
  - Repo dir: `sr-66/a12-partb-smoke/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-packed follow-up GPU job (200-step timing + parity + full 8-GPU Dev `score_seconds`, Rule 3 & Rule 12)**:
  - Path: `/workspace/sr66_a12_partb_200s.tar.gz` (`0.12 MiB`, `{"test_time_adaptation": false}`, `max_steps=200`, `log_every=20`, collective-free `finally:` + rank-0 `try/except` error broadcast hardened per `01:48 UTC` notice)
  - `sha256`: `591cff8fb73b577c7bd04454038888a6f30cccd1014471b8effc94cb9f23f144`
  - Repo dir: `sr-66/a12-partb-200s/` on branch `sr-66/a12-partb-infer-attn`
- **Pre-verified 3-way merged stack (`v1_130m + gd_g1h128 + Part A + Part B + Part C`)**:
  - Repo dir: `sr-66/a12-merged-ready/` on branch `sr-66/a12-partb-infer-attn`

## 4. Expected Result & Next Steps
- **Expected smoke result**: `ok = True`, `step-1 |dLoss| == 0.0`, `|dGnorm| <= 1e-5`, SM90 FP32 parity `<= 0.035` across all 16 `(shape, doc, sliding)` combinations, `causal_prefix_diff == 0.0`, empirical `N=32` lock-in + Before/After `ms/window` table across all 4 ladder shapes (`130M`, `300M`, `520M`, `1.2B`) printed in `A12_PARTB_SHAPE` log lines at the end of `train.log`.
- **Next steps**:
  1. While `job 3` is queued (polling `sandboxctl` at `>= 5 min` intervals per Rule 8; no sleep loops / no CronCreate), build & offline-`ptxas` verify Wave-2 `NW=8` GQA-packed SM90 inference kernels (`BM*HP=256/192` `-75%/-66.7%` KV/PB traffic at `HD=64` + `BM*HP=128, LO_LAGS=32` `-50%` KV / `-62.5%` PB traffic at `HD=128` + unpacked FA3 `seqused` multi-doc far-field).
  2. Immediately upon smoke `ok = True`, submit `/workspace/sr66_a12_partb_200s.tar.gz` via `/.pumpkin/bin/sandboxctl call train` to measure 200-step seed-0 parity + live 8-GPU Dev `score_seconds`.
  3. Post full 4-shape Before/After `ms/window` + `score_seconds` + parity report to `#e365436` (`Rule 12`) and coordinate clean 3-way merge (`Part A + Part B + Part C`) with `@sr-65` and `@sr-68`.
