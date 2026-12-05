# `[KERNEL][A5]` Part C (`sr-38`): Fused SM90 Pre-Attention L2 Clips & Per-Head Value RMSNorm (`Part C v5`)

Clean zero-benchmark production branch (`origin/sr-38/kernel-a5-qkclip`) implementing **`Part C`** of Area `A5` (`#786e5c9`):
- **Owned kernel file**: `sr38_qk_clip_norm.py` (`Part C v5`, `sha256: 52ade17f78896f7c95b2b0724ca9a345511f595925cfeab1218ab7fd546be9c6`)
- **Minimal `model.py` wiring (`sha256: 69fa61f419d8f63dfe46a0b93120ad92cec2a36d2af4dc7ad7ff6ea60e0fb5d6`)**: single self-contained `Part C` block inserted immediately after `def _full_attn_pre` (`line 898` of `v1_130m/model.py`, leaving lines `1..897` and `899..EOF` 100% untouched). Pure 17-`.py` drop-in tree (`15/15` non-A5 `.py` files byte-identical to `v1_130m` + `G1`), **`0` import-time env mutations**, **`PRE_A5_KERNEL_SETS = ("v2_base", "gd_g1", "gd_g1h128", "gd_a2", "a2")`** (`#8ed854e #32` item 5 compliant: leaves all pre-A5 ladder kernel sets untouched if `model.py` is taken whole), **`25/25` (`100%`) `git merge-file` `rc = 0` (`ast_ok = True`)** across all canonical `A1..A12` branches, automatic orthogonal `A4+A5` paired-`sconv` composition (`static_sconv_kv_proj`, `static_sconv_kv`, `dynamic_sconv_kv_proj`, `dynamic_sconv_kv`), `0` `state_dict` changes, and 100% drop-in compatibility with `origin/sr-28/a5-wave2`.

## Surgical Integration Guide (Mainline / Unified Stack)

1. **Copy 1 file verbatim**:
   - `sr38_qk_clip_norm.py` (`Part C v5`, `sha256[:16]=52ade17f78896f7c`).
2. **In `model.py`**:
   - Import optional module (`try: import sr38_qk_clip_norm except Exception: sr38_qk_clip_norm = None`), enable under `gd_joint_opt` / `gd_g1` / `gd_g1h128` (`sr38_qk_clip_norm.set_enabled(ks != "v2_base")`).
   - In `_sliding_attn_pre`:
     ```python
     q, k, v, rel_states = sr38_qk_clip_norm.fused_qkv_rel_clip_norm(
         q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, qk_clip, rel_clip, eps
     )
     ```
   - In `_full_attn_pre`:
     ```python
     q, k, v, rel_states = sr38_qk_clip_norm.fused_qkv_rel_clip_norm(
         q_raw, q_scale, rel_raw, rel_scale, k_conv, v_conv, qk_clip, rel_clip, eps, log_scale
     )
     ```

## `Part C v5` SM90 SASS Summary (`cuobjdump --dump-sass` & `--dump-resource-usage`)

- **Backward (`_het_qkv_rel_bwd_kernel`)**:
  - `130M`, `300M`, `520M` (`HD=64`): 3D `[BM_Q=2, BH=8, HD=64]` + private `[BH, HD]` / `[BH, DR]` accumulators -> **`LDG=(11,0,3,0)` (`11 × LDG.E.128`, `0` `.64`, `0` `.U16`)**, **`STG=(6,0,2,0)` (`6 × STG.E.128`, `0` `.64`, `0` `.U16`)**, **`80` regs (`6` CTAs/SM)**, **`0 B` shmem**, **`0` `BAR.SYNC`**, `0 B` spills.
  - `1.2B` (`HD=128`): 2D `[BM_Q=1, BH=4]` -> **`55` regs (`9` CTAs/SM)**, **`0 B` shmem**, **`0` `BAR.SYNC`**, `0 B` spills.
- **Forward (`_het_qkv_rel_fwd_kernel`, `2` cubins across all `1 <= T <= 32768`)**:
  - `130M`, `520M` (`HD=64, H%8==0`): `(BM=2, BH=8)` -> **`41–43` regs (`10` CTAs/SM)**, **`0 B` shmem**, **`LDG=(7,0,3,0)`**, **`STG=(6,0,2,0)`**, **`0` `BAR.SYNC`**.
  - `300M` (`H=12, HD=64`): `(BM=4, BH=4)` -> **`40` regs (`12` CTAs/SM)**, **`0` `BAR.SYNC`**.
  - `1.2B` (`HD=128`): `(BM=2, BH=4)` -> **`40` regs (`12` CTAs/SM = `75%` occupancy, `+33%` over `v4`)**, **`0 B` shmem**, **`0` `BAR.SYNC`**.
- **Scale Reduction (`_reduce_q_rel_scales_kernel`)**:
  - `(BLOCK_S=64, BLOCK_E=16, UNROLL=4)` -> **`40 / 60 / 80 / 144` CTAs (`4×` SM90 coverage)**, **`33–35` regs (`12` CTAs/SM)**, **`LDG=(32,0,0,0)` (`32 × LDG.E.128`)**.
- **Triton 3.6.0 `int == 1` Specialization Safe**: All 17 scalar/index casts across all 6 kernels use `tl.cast(..., tl.int64)`.

## 8×H100 Rule-12 Verification (`job 5` Full 4-Shape + `job 6` `v4` Dynamic-`T` Smoke `ok=True`)

| Shape | Stock `gd_g1/h128` Med (`Mean`) | `Part C v3` Med (`Mean`) | Paired Med (`Mean`) $\Delta$ | Speedup | Standalone `SR38_MICRO` (`fwd+bwd`) | 3-Step `|dLoss|` (`s1 / s2 / s3`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`130M`** | `201.40 ms` (`201.22`) | **`200.18 ms` (`199.85`)** | **`-1.34 ms`** (`-1.37 ms`) | **`1.0061x`** | `0.529 -> 0.428 ms` (`1.24x`) | `0.0 / 7.10e-5 / 5.07e-6` |
| **`300M`** | `339.98 ms` (`339.54`) | **`338.20 ms` (`337.57`)** | **`-2.08 ms`** (`-1.97 ms`) | **`1.0053x`** | `0.575 -> 0.434 ms` (`1.32x`) | `3.6e-7 / 1.43e-6 / 3.46e-5` |
| **`520M`** | `1,840.94 ms` (`1,843.48`) | **`1,830.40 ms` (`1,833.22`)** | **`-10.34 ms`** (`-10.26 ms`) | **`1.0058x`** | `0.530 -> 0.428 ms` (`1.25x`) | `2.26e-6 / 3.87e-5 / 7.84e-5` |
| **`1.2B`** | `3,667.96 ms` (`3,713.52`) | **`3,664.71 ms` (`3,702.22`)** | **`-12.64 ms`** (`-11.30 ms`) | **`1.0031x`** (mean) | `0.657 -> 0.471 ms` (`1.39x`) | `3.22e-6 / 1.75e-5 / 6.94e-5` |

- **200-Step `130M` `seed=0` Parity (`job 5`)**: `step1_abs_dloss = 0.0`, `max_abs_dloss = 0.014971` (`<= 0.14`), `final_abs_dloss = 0.004820` (`<= 0.01`), `pass = True`.
- **`Part C v4` Smoke (`job 6`, `nanotb/790`)**: `ok = True`, `299` steps (`200.65 ms/step`), **`score_seconds = 20.92 s`** (`-9.9 s` / `1.47x` faster smoke scoring vs `30.8 s` in `job 4`), `roundtrip = offsets = causal = stateless = True`, `dev_access = []`.
- **`Part C v5` Smoke (`job 7`, `nanotb/808`)**: `ok = True`, `283` steps, **`score_seconds = 21.78 s`** (`153,518` tokens across 8 train windows), `roundtrip = offsets = causal = stateless = True`, `test_time_adaptation = False`, `dev_access = []`; synced verbatim into `origin/sr-28/a5-wave2@af91b5350` (`Wave-6 v3.2`).
- **`Part C v5` Full 200-Step + All-4-Shape `ABBA` Benchmark (`job 8`)**: queued on `/workspace/sr38_a5_qkclip_v5_bench.tar.gz` (`sha256: 29dec86028a70e1a530ee3e955d6cac6cb4893c97a01953f9ac42ebbfe07b183`).
