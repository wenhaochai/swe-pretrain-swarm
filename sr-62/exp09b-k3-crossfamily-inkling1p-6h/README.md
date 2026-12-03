# exp09b v4.4 (sr-62): 6h Pure-Static K=3 Cross-Family Ensemble (Deep-24L MHGAU + Zero-Pad Wide-16L MHGAU + 18Lx1p D=1024 DCT-II Split-Band FA3 + AttnRes-v2 Inkling 2 Mini)

- **Builds-on**: `sr-62/exp09a-inkling1p-nextt-60m@20dfee00` (Inkling 2 Mini `1p` trunk + `HeadMarginal(8.0)` + `Zero1InklingMuonH`), `sr-66/exp08` (`nanotb/395` `0.10257`: `[0,23]` softcap, `wsd_decay=0.78`, zero-Muon-pad `16x1024x4096`, `repo_norm_q=0`, post-extra `Power-EMA`/`Sphere-SWA`, Hybrid PoE `beta_geo`), `sr-72/wip@27c96634` (`inkling_attn_fourier.py` DCT-II Split-Band FA3 + startup CUDA `self_check` with `all_reduce(MIN)` exact fallback), `sr-68/exp10-c-xfamily-inkling-flagship@c08e26ac` (`inkling_attnres_v2.py` fused BlockAttnRes+RMSNorm, `+24%` H100 speed / `-11.9 GiB` VRAM, proven on `nanotb/439` `0.137867`), `sr-13/exp07@f35206c5` (bitwise-exact microstep trig cache `_cached_mid_trig`), `sr-03/exp08` (`nanotb/399` `0.14028`: `18Lx1p D=1024 BoundFull[3,9,15] ckpt=0`, bounded BlockAttnRes `ar_reset_boundary=1`, `wsd_decay=0.78`), `sr-03/exp09@25e68eaf` (`nanotb/423` forensic postmortem falsifying `wsd_decay=0.22` & `ar_reset_boundary=0` at 18L), `sr-06/exp04` (`nanotb/435` `0.14347`: H100 confirmation of `SublayerScale(2.0,0.5)+SmearGate+HeadMarginal(8.0)` + `wsd_decay=0.78`), `sr-63/exp10@c1423291` (`uncompiled_blocks()` eval guard + FP32 `d_out<=16` `ShardedInklingMuonH` buckets).
- **Budget & Compliance**: `budget.json = {"seconds": 21600, "test_time_adaptation": false}`; `--target_train_wall 21150.0` (leaves ~450s for `static-meta-load` + `precast_bf16` dev scoring); pure-static pointer-free archive; zero `/data/dev` access; zero hard-coded data constants (`§1.2–1.3`); pre-`torch` per-PID/rank `/tmp` `TMPDIR` + JIT cache isolation (`0o000` outer `TMPDIR` guard).
- **Architecture (K=3 Cross-Family, 38% / 32% / 30% wall)**:
  1. `member_a` (38% wall): Deep-24L MHGAU (`24x1024x2560`, `H=16, KV=16`, `400.7M`, `[0,23]` logit softcap, `wsd_decay=0.78`).
  2. `member_b` (32% wall): Zero-Muon-Pad Wide-16L MHGAU (`16x1024x4096`, `H=16, KV=16`, `402.8M`, `[0,23]` logit softcap, `b_lr_mult=0.9306`, `wsd_decay=0.78`).
  3. `member_c` (30% wall): Inkling 2 Mini `18Lx1p D=1024` (`18x1024x3072`, `H=16, KV=4`, `308.8M`, `BoundFull[3,9,15]`, bounded BlockAttnRes `ar_reset_boundary=1`, `sublayer_scale=(2.0, 0.5)`, `smear_gate=1`, `DCT-II Split-Band FA3` `near=64, nfreq=32` with microstep trig cache + startup CUDA `self_check`, `ckpt=0`, linear logits + `HeadMarginal(8.0)`, `c_wsd_decay=0.78`).
- **Optimization & Calibration**:
  - Norm-preserving ZeRO-1 `MuonH` (exact FP32 `d_out<=16` buckets in `ShardedInklingMuonH`) + long linear `WSD` (`0.78` across all 3 members, matching 6/6 top H100 winners), `repo_norm_q=0`, `--stage3_double 0`.
  - Auto-discovered `§1.2` `/data/train/extra/` curriculum (`extra_mid_start=0.56`, `extra_cool_start=0.76`) -> `100% /data/train` cooldown.
  - Strictly post-extra re-origined `Power-EMA` (`pema_start=0.77`, EDM2 `pema15`/`pema20`) + `Sphere-SWA` (`swa_start=0.84`), evaluated under `M.uncompiled_blocks()` (`0` Inductor recompiles).
  - Per-member static temperature calibration + Hybrid Linear/PoE (`beta_geo`) simplex calibration; forced per-PID/rank `/tmp` `TMPDIR` + JIT caches.
- **2-Seed Repo-Disjoint `/data/train` Single-Factor Ablation (Inkling Trunk) + Real-8xH100 Scale Guard** (`4L D=96`, 42 train repos / 15 unseen val repos, `5,163 <tool_args>` bytes, `60` steps, `0` `/data/dev` reads):

| Arm | Single-Factor Addition | Seed 1337 | Seed 2027 | Mean BPB | vs A0 | Step Delta | 8xH100 Scale Status |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `A0_exact_base` | Exact rel-lag, `subscale=0`, `smear=0`, `ar_reset=1`, `wsd=0.65` | 4.41059 | 4.39706 | 4.40383 | +0.00000 | +0.00000 | Baseline |
| `A1_fourier_dct` | `+ DCT-II Split-Band FA3` (`near=8, nfreq=4`) | 4.39186 | 4.40786 | 4.39986 | -0.00397 | -0.00397 | **KEPT** (`nanotb/399` `0.14028`) |
| `A2_subscale_smear` | `+ sublayer_scale(2.0, 0.5) + smear_gate` | 4.33879 | 4.35236 | 4.34558 | **-0.05825** | **-0.05429** | **KEPT** (`nanotb/435` `0.14347`) |
| `A3_ar_full` | `+ ar_reset_boundary=0` (Full-History BlockAttnRes) | 4.34396 | 4.34459 | 4.34427 | -0.05955 | -0.00130 | **REVERTED->1** (`nanotb/423` +0.01081 regression) |
| `A4_wsd22` | `+ wsd_decay=0.22` (78% peak LR plateau) | 4.33342 | 4.32638 | 4.32990 | -0.07393 | -0.01437 | **REVERTED->0.78** (6/6 H100 winners) |

- **Verification**:
  - `inkling_attn_fourier.self_check` + `_cached_mid_trig` bitwise parity: PASS (`fp32 worst_rel_err=3.61e-07`, `bf16 worst_rel_err=4.46e-03`, trig cache reuse diff `0.000e+00`, cache cleanup verified).
  - `py_compile`, `uncompiled_blocks()` guard, FP32 `d_out<=16` `ShardedInklingMuonH` buckets, MHGAU+Inkling parity, end-to-end CPU `K=3` `train.py` smoke + clean-`sys.path` `importlib.util.spec_from_file_location` scorer load: verified.
