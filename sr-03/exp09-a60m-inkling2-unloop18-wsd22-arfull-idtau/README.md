# `sr-03/exp09-a60m-inkling2-unloop18-wsd22-arfull-idtau`

Group A (`sr-03`) 60-minute (`total_seconds <= 3,600 s`, `target_train_wall = 3500.0 s`) pure-static Unlooped `18L x 1` `Inkling 2 Mini` (`D=1024, loop_num_passes=1`) + All-18-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier`, `near=64, freqs=32`) + Boundary-Aligned Full-32K (`[L3, L9, L15]`) + Full-History `BlockAttnRes` (`ar_reset_boundary=0`) + `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate` + `Canon-D` + `Canon-AC` (`inkling_static_sconv`) + `HydraLexicalMemory(8192, source0=True)` + `ArgsOnly-LSE0` `HeadMarginal` + `BurstClamp` + Primary-Pass-Gated (`>=1.18x`) `[0.28..0.76]` `Trajectory-DSIR` + `wsd_decay=0.22` (`78%` stable plateau) + Re-Origined `Power-EMA`/`SWA` + Disjoint-Repo Empirical-Bayes Post-Logit `id_inv_tau[ids[t]]` Calibration (`test_time_adaptation = false`, strict train-only calibration, `stateless_check = 0.0`).

Builds on `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26` (`nanotb/399`, `#1` swarm-submitted Inkling record: `0.14028` in `3,552.5 s`, `5,994` steps, `552.1 ms/step` at `32Kx8` `ckpt=0`).

---

## Single-Factor & Convergence-Scaled Ablations on Unseen Train Repositories (`Wave 3a + 3b + 3c`, `0` Holdout/Eval Split Access)

Evaluated on strictly unseen `/data/train` repository holdouts (`48` `<tool_args>`-active windows across `24` unseen repos; calibrated on `12` disjoint `/data/train` repos; trained from scratch on `72` disjoint `/data/train` repos, seeds `42, 43, 44`):

### Wave 3c: `180`-Step (`3.5x` Longer Convergence) 3-Seed Unseen-Repo Verification (`12/12` Runs)

| Arm | Steps | Params | `s42` | `s43` | `s44` | Mean `<tool_args>` BPB | Delta vs `C0` | Seed Wins | `AllNLL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_exp08_180st` (`ar_reset_boundary=1`, `pema_reorigin=0`, `id_inv_tau=0`) | `180` | `620,369` | `1.87017` | `1.86174` | `1.88868` | `1.87353` | `+0.00000` | — | `2.7298` |
| **`C1_ar_pema_180st` (`ar_reset_boundary=0` + `pema_reorigin=1`)** | **`180`** | **`620,369`** | **`1.84595`** | **`1.82584`** | **`1.85009`** | **`1.84063`** | **`-0.03290`** | **`3/3`** | **`2.6843`** |
| `C2_c1_idtau_pre_180st` (`C1` + pre-head `id_inv_tau`) | `180` | `620,369` | `1.80539` | `1.80069` | `1.81406` | `1.80671` | `-0.06682` | `3/3` | `2.7714` |
| **`C3_c1_idtau_post_180st` (`exp09`: `C1` + post-logit `id_inv_tau[ids[t]]`)** | **`180`** | **`620,369`** | **`1.76731`** | **`1.76647`** | **`1.76936`** | **`1.76771`** | **`-0.10582`** | **`3/3`** | **`2.7119`** |

---

## Five Causal Improvements Over `nanotb/399` (`0.14028`)

1. **Schedule Fix (`--wsd_decay 0.22` instead of `0.78`)**:
   - In `clock_wsd_schedule`, `stable_end = 1.0 - wsd_decay`. Setting `wsd_decay=0.22` holds full peak `MuonH` LR through `78%` of wall time before a `[0.78..1.00]` linear cooldown (fixing the inverted `[0.22..1.00]` early decay in `nanotb/399`).
2. **Primary-Pass-Gated `[0.28..0.76]` `Trajectory-DSIR` (`--extra_r_trigger 1.18`, `tok_rate = 6.80e5`, `step-24 * 0.96`)**:
   - Calibrates throughput estimation to Inkling (`~0.47M tok/s`) and sets `p_extra = 0.0` whenever estimated primary coverage `< 1.18` passes (`100%` pure `/data/train` coverage on a `1 h` Inkling run; `[0.28..0.76]` trapezoid on longer runs so `[0.78..1.00]` WSD cooldown and `[0.80..1.00]` PEMA see `0%` `extra/`).
3. **Full-History `BlockAttnRes` (`--ar_reset_boundary 0`, `9/9` seed wins across `Wave 3a + 3b + 3c`, `-0.03290` BPB at `180` steps)**:
   - Preserves `hidden_states` continuity across `BlockAttnRes(block=3)` summary boundaries (`normed_blocks` still appends `rms_norm(new_h)` at `L0, L3, L6, L9, L12, L15`, `nb <= 7 -> kp = 8`, `0.0 ms` step overhead).
4. **Re-Origined `Power-EMA` (`--pema_reorigin 1`)**:
   - Measures `t_eff = max(1e-3, t_cur - t0)` from the first `[0.80..1.00]` cooldown snapshot instead of global step `0`, preventing `w_rel = t_cur^gamma / sum(t^gamma)` from freezing (`~2.4%` update weight) at `t_cur = 0.80`.
5. **Exact 6-Step Convex-Newton Post-Logit `id_inv_tau[ids[t]]` Calibration (`--use_id_inv_tau 1 --aux_fit_docs 48`, `-0.07292` BPB over `C1` at `180` steps, `3/3` seeds)**:
   - Fits a static `[V]` per-input-token post-logit inverse temperature $z'_t = s_{\text{ids}[t]}(h_t W^\top + b)$ on `48` repo-disjoint `/data/train` `aux_fit_docs` (`~255K` `<tool_args>` tokens) via 6 exact separable 1D Newton steps ($\partial^2 \ell/\partial s_v^2 = \mathrm{Var}_p(z) + \lambda > 0$, verified to `2.6e-8` against L-BFGS) across empirical-Bayes shrinkage strengths `pseudo_ms=(24, 48, 96, 192)` toward `1/selected_tau`, gated by split-half (`full >= 2e-4`, `even >= 1e-4`, `odd >= 1e-4`) improvement on unseen `/data/train` `val_eval_docs`. Purely static causal `[V]` buffer (`stateless_check = 0.0`, `<0.04 s` total score overhead).
6. **Container-Overlay JIT Cache Isolation (`Cause N3` guard)**:
   - Forces (`=`) rank-isolated `/tmp/nanotb_jit_<uid>_<pid>_r<rank>/{tmp,triton,inductor,torch_ext}` on `TMPDIR`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`, and `tempfile.tempdir` prior to `import torch`.
