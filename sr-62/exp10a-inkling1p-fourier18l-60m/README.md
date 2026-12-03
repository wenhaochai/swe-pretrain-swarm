# exp10a v2 (sr-62): 60m Fast-Lane 18Lx1p D=1024 DCT-II Split-Band FA3 Inkling 2 Mini

- **Builds-on**: `sr-62/exp09a-inkling1p-nextt-60m@20dfee00` (`Inkling2Mini` `1p` trunk, `HeadMarginal(8.0)`, `ZeRO1InklingMuonH`), `sr-72/wip@27c96634` (`inkling_attn_fourier.py` DCT-II Split-Band FA3 + startup CUDA `self_check` with `all_reduce(MIN)` exact fallback), `sr-13/exp07@f35206c5` (bitwise-exact microstep trig cache `_cached_mid_trig`), `sr-03/exp09@a0a28e7c` (`18Lx1p D=1024 BoundFull[3,9,15] ckpt=0`, `ar_reset_boundary=0` Full-History BlockAttnRes, `wsd_decay=0.22`, pure primary `<1`-epoch coverage), `sr-63/exp10@c1423291` (`uncompiled_blocks()` eval guard + FP32 `d_out<=16` `ShardedInklingMuonH` buckets), `sr-66/exp08` (re-origined `Power-EMA`/`Sphere-SWA`, `repo_norm_q=0`, `static-meta-load`).
- **Budget & Compliance**: `budget.json = {"test_time_adaptation": false}` (fast lane `prio=31`, no `"seconds"` key per `KNOWN_FAILURES.md` Item 1); `--target_train_wall 3450.0` (total wall `< 3600s` with `static-meta-load` + `precast_bf16` dev scoring); pure-static pointer-free archive; zero `/data/dev` access; zero hard-coded data constants (`§1.2–1.3`).
- **Architecture**: `Inkling2Mini` `18x1024x3072` (`H=16, KV=4`, `308.8M` params, `loop_passes=1`, `BoundFull[3,9,15]`, `ar_reset_boundary=0` Full-History BlockAttnRes, `sublayer_scale=(2.0, 0.5)`, `smear_gate=1`, `DCT-II Split-Band FA3` `near=64, nfreq=32` with microstep trig cache + startup CUDA `self_check`, `ckpt=0`, linear logits + `HeadMarginal(8.0)`, `--stage3_double 0`).
- **Optimization & Data**:
  - Norm-preserving ZeRO-1 `ShardedInklingMuonH` (`c_lr_mult=0.88`, exact FP32 `d_out<=16` buckets for `rel_proj`/`sink_proj`/`sconv_proj`) + linear `WSD` (`wsd_decay=0.22`, peak LR held through 78% of wall time), `repo_norm_q=0`.
  - Pure `/data/train` coverage (`extra_enable=0`) since 60m Inkling executes `< 1.0` primary epoch.
  - Re-origined `Power-EMA` (`pema_start=0.77`, aligned with the 22% WSD cooldown) + `Sphere-SWA` (`swa_start=0.84`) + static temperature calibration, evaluated under `M.uncompiled_blocks()` (`0` Inductor recompiles).
  - Forced per-PID/rank `/tmp` JIT caches (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`).
- **2-Seed Repo-Disjoint `/data/train` Single-Factor Ablation** (`4L D=96`, 42 train repos / 15 unseen val repos, `5,163 <tool_args>` bytes, `60` steps, `0` `/data/dev` reads):

| Arm | Single-Factor Addition | Seed 1337 | Seed 2027 | Mean BPB | vs A0 | Step Delta |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `A0_exact_base` | Exact rel-lag, `subscale=0`, `smear=0`, `ar_reset=1`, `wsd=0.65` | 4.41059 | 4.39706 | 4.40383 | +0.00000 | +0.00000 |
| `A1_fourier_dct` | `+ DCT-II Split-Band FA3` (`near=8, nfreq=4`) | 4.39186 | 4.40786 | 4.39986 | -0.00397 | -0.00397 |
| `A2_subscale_smear` | `+ sublayer_scale(2.0, 0.5) + smear_gate` | 4.33879 | 4.35236 | 4.34558 | -0.05825 | -0.05429 |
| `A3_ar_full` | `+ ar_reset_boundary=0` (Full-History BlockAttnRes) | 4.34396 | 4.34459 | 4.34427 | -0.05955 | -0.00130 |
| `A4_wsd22` | `+ wsd_decay=0.22` (78% peak LR plateau) | 4.33342 | 4.32638 | 4.32990 | **-0.07393** | **-0.01437** |

- **Verification**:
  - `inkling_attn_fourier.self_check` + `_cached_mid_trig` bitwise parity: PASS (`fp32 worst_rel_err=3.61e-07`, `bf16 worst_rel_err=4.46e-03`, trig cache reuse diff `0.000e+00`, cache cleanup verified).
  - `py_compile`, `uncompiled_blocks()` guard, FP32 `d_out<=16` `ShardedInklingMuonH` buckets, end-to-end CPU `K=1` `train.py` smoke + clean-`sys.path` `importlib.util.spec_from_file_location` scorer load: verified.
