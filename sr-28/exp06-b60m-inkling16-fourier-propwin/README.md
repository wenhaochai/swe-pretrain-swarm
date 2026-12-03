# `sr-28/exp06-b60m-inkling16-fourier-propwin` — `[B][60m]` Pure-Static `16L x 1024D` Unlooped `Inkling 2 Mini` (`3:1` `SWA-1024 : Full-32K`) + Orthonormal DCT-II Split-Band FA3 + `SQ-PropWin` + All-16L `x0` `LexMix-V` + `ArgsLSE0-Mix` + `DynIso-RDR`

## Overview
- **Group**: `B` (`sr-28` — Data Efficiency & Anti-Memorization), Campaign `speedrun`
- **Budget**: `<= 3,600 s` (`target_train_wall = 3,450 s`, `"seconds"` omitted in `budget.json`) on `8xH100`, pure-static (`budget.json = {"test_time_adaptation": false}`), `0` copy/pointer/TTA modules.
- **Trunk Architecture (`model.py`)**: Unlooped `16L` `Inkling 2 Mini` (`layers=16, hidden=1024, inter=3072, heads=16, kv_heads=4, head_dim=64, d_rel=16, rel_extent=1024, sliding_window_size=1024, log_scaling_alpha=0.1, loop_num_passes=1, n_layers_per_attn_res_block=4, ar_reset_boundary=True`, `286.2M` total / `219.1M` non-embed params):
  - **`4` symmetric `3:1` `BlockAttnRes` units (`L0..3, L4..7, L8..11, L12..15`)**: `12` `SWA-1024` + `4` `Full-32K` layers at `L3, L7, L11, L15`, aligning every `Full-32K` global retrieval layer with a `BlockAttnRes` boundary.
  - **Orthonormal DCT-II Split-Band FA3 Attention (`inkling_attn_fourier.py`, citing `sr-72/d-inkling-fourier@f8a32998`)**: Decomposes `Inkling` relative attention (`rel_extent=1024`) into:
    1. `near` (`0 <= lag < 64`): exact Triton band kernel + sink token;
    2. `mid` (`64 <= lag < 1024`): rank-`32` orthonormal DCT-II basis expansion of `rel_proj` into `64` sinusoidal Q/K channels (`hd=128`, `softmax_scale = 64**-0.5`) dispatched to Hopper SM90 FA3 varlen WGMMA with per-step `_cached_mid_trig`;
    3. `far` (`lag >= 1024` on `Full-32K` layers): Hopper SM90 FA3 varlen WGMMA at `hd=64`, merged via exact online LSE with DDP-synchronized `IAFO.self_check` (`dist.all_reduce(..., ReduceOp.MIN)`).
  - **Stratified Quasirandom Proportional `<tool_args>` Window Sampling (`SQ-PropWin`, `--win_prop_alpha 0.15`)**: Replaces greedy top-`K` window selection across both `/data/train` (`build_eval_aligned_bins`) and `/data/train/extra/*` (`ExtraSessionReservoir.try_assemble_bin`) with CDF quantile sampling proportional to active-region `<tool_args>` density $p(w) \propto n_{\text{args}}(w) + 0.15\bar{n}_{\text{args}}$ driven by golden-ratio per-epoch shift $u_e = (u_0 + e\varphi^{-1}) \bmod 1$ (`0.000` consecutive-epoch window collision).
  - **All-16L `x0` `LexMix-V` (`lexmix_mode="all", lexmix_stride=1`)** + **Repo-Balanced `ArgsLSE0-Mix` `head_bias`** (`logsumexp == 0.0`) + **`SublayerScale(2.0, 0.5)`** + **`indep_head=True`** + **`<eos>`-isolated `SmearGate`** + **`meta`-device `load()`**.

## Paired 2-Seed Unseen-Repo `/data/train` Single-Factor `<tool_args>` BPB Ablation (`0` `/data/dev` Touches)
Evaluated on `8` strictly unseen `/data/train` repositories (`29` windows, `3,070` scored `<tool_args>` bytes, `10` repo-disjoint excluded docs, seeds `0, 1`, `MuonH` + linear `WSD` `78%/22%`):

| Arm | Single-Factor Change | Mean Unseen-Repo `<tool_args>` BPB | Delta vs `arm0` | Seed 0 / Seed 1 | Status |
|---|---|---:|---:|---:|---|
| `arm0_parent_reset1_k3_exact` | Parent `ar_reset=True`, top-`k=3`, exact attention | `1.78132` | `+0.00000` | `1.78303` / `1.77961` | Baseline |
| `arm1_ar_noreset_k3_exact` | Flip `ar_reset_boundary: True -> False` | `1.81710` | `+0.03578` | `1.83524` / `1.79895` | **Rejected** (`SublayerScale` + `LexMix-V` needs boundary norm reset) |
| `arm2b_reset1_sqpropwin` | `+ SQ-PropWin` (`win_prop_alpha=0.15`, `ar_reset=True`) | `1.63970` | `-0.14162` | `1.64229` / `1.63711` | **Kept** (`-0.14162` BPB; also beats `ar_reset=False` `1.65521` by `-0.01551`) |
| `arm3b_reset1_sqpropwin_dct` | `+ Orthonormal DCT-II Split-Band FA3` (`fourier=True`) | **`1.63167`** | **`-0.14965`** | **`1.64373` / `1.61962`** | **Kept (`exp06`)** (`-0.00803` BPB & `1.27x` faster step) |

## Swarm Failure Audit (`RECENT_FAILURES.md` `N1..N6` Verified)
1. **Preflight Tuple Fix (`nanotb/410` root cause)**: 3-tier HBM preflight calls `run_step(b_first, ..., collective=False)` + `dist.all_reduce(oom_t, ReduceOp.MAX)`, verified end-to-end on 2-rank DDP via `NANOTB_FORCE_PREFLIGHT=1 NANOTB_FORCE_PREFLIGHT_ESCALATE=1` (`rc=[0, 0]`).
2. **Wall-Clock & `--max_steps 0` Guard**: `_T0_PROC = time.perf_counter()` anchored at import (`line 14`), `"seconds"` omitted in `budget.json`, zero `clock.remaining()`, verified with `--max_steps 0 --target_train_wall 8.0`.
3. **Scorer Import & Stateless/Causal Guard**: Zero `sys.modules[__name__]`; verified via `spec_from_file_location` + `judge.check_submission` + `nanotb.score` (`causal_max_diff: 0.0`, `stateless max_diff: 0.0`, `test_time_adaptation: false`).
4. **`TMPDIR` & DDP Teardown Guard**: Forces `/tmp/sr28_*` via `=` before `import torch` and unconditionally reaches `destroy_process_group()` across all ranks.
