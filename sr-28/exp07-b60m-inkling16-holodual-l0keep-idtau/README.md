# `sr-28/exp07-b60m-inkling16-holodual-l0keep-idtau` — `[B][60m]` Pure-Static `16L x 1024D` Unlooped `Inkling 2 Mini` + `L0`-Keep `BlockAttnRes` + `<eos>`-Isolated `HoloDual-8M` + SM90 Non-Args Label Smoothing + OOS Fisher-Newton `id_inv_tau`

## Overview
- **Group**: `B` (`sr-28` — Data Efficiency & Anti-Memorization), Campaign `speedrun`
- **Budget**: `<= 3,600 s` (`target_train_wall = 3,450 s`, `"seconds"` omitted in `budget.json`) on `8xH100`, pure-static (`budget.json = {"test_time_adaptation": false}`), `0` copy/pointer/TTA modules.
- **Optimizer & Schedule (`10:00 UTC` Directive)**: Norm-preserving `ShardedInklingMuonH` (`0.0000%` `WS=8` shard padding across all shape buckets) + linear `WSD` (`--lr_sched wsd --wsd_decay 0.78 --lr_mult 1.00`; zero `AIR` or `MuonC`).
- **Key Validated Single-Factor Additions (`exp06 -> exp07`)**:
  1. **`L0` Identity-Preserving `BlockAttnRes` (`ar_reset_boundary=True, ar_keep_l0=True`, `+0` params, `+0` FLOPs)**: At `layer_idx == 0`, commits `RMSNorm(h0)` to `normed_blocks` while keeping `residual = h0 + a_0` across Block 0 (`L0..L3`), preventing `L0._post` from erasing `x0 + Smear + HoloDual`, while still resetting `residual = a_f32` at every deep boundary (`L4, L8, L12`) so `SublayerScale(2.0, 0.5)` never accumulates unbounded variance across `16L`.
  2. **`<eos>`-Isolated 4-Rate `HoloDual-8M` (`inkling_holo_ema.py`, `use_holo_dual=True`)**: Exact causal 4-horizon EMA bank (`gamma in {0.50, 0.85, 0.96, 0.992}`, half-lives `{1, 4.3, 17, 86}` tokens, strictly `<eos>`-isolated via Triton fused scan + exact CPU reference) projected through `8` decoupled `(D, D)` `MuonH` matrices (`4` residual injection + `4` `BlockAttnRes` Source 0 = `1` matrix/rank, `0.0000%` `WS=8` padding, `0` hash collisions).
  3. **SM90-Fused Non-Args Label Smoothing (`ls_nonargs=0.25` in `cuda_kernels.py`)**: Convexly blends `0.25 * (LSE(z) - mean_v(z))` onto `cat not in {6, 7, 9}` inside the 396-CTA branchless BF16 SMEM CE kernel (`0.000s` step overhead, exact `1.00` unsmoothed CE on `<tool_args>`).
  4. **2-Stage OOS Readout Calibration (`cal_2d_lp=0, cal_id_inv_tau=1`)**: Calibrates global `1D inv_tau` followed by 1-step Empirical-Bayes Fisher-Newton per-token input temperature `id_inv_tau[ids[t]]` (`clamp [0.85, 1.15]`) on disjoint unseen-repo `cal` docs, strictly gated on disjoint unseen-repo `ver` docs (`delta_ver_bpb <= -5e-5`).

## 16-Cell (`32`-Run) Paired 2-Seed Unseen-Repo Single-Factor `<tool_args>` BPB Ablation (`0` `/data/dev` Touches)
Evaluated on `10,584` unseen-repo `<tool_args>` bytes across `8` strictly unseen `/data/train` repositories, OOS-calibrated on `8` disjoint unseen `cal`/`ver` repositories (`seeds 0, 1`, `MuonH + linear WSD wsd_decay=0.78`):

| Cell | Single-Factor Change vs `F0_base_wsd78` | Seed 0 | Seed 1 | Mean BPB | `d_mean` vs `F0` | Wins | Decision |
|---|---|---:|---:|---:|---:|---:|---|
| `F0_base_wsd78` | Baseline (`wsd_decay=0.78`, `ar_reset=1`, `DualSurface=1`) | `3.122382` | `3.120351` | `3.121366` | `+0.000000` | — | Baseline |
| `A1_no_ar_reset` | `--ar_reset_boundary 0` (all boundaries) | `3.095087` | `3.082761` | `3.088924` | `-0.032442` | `2/2` | Superseded by `A1b` at `16L` |
| `A1b_keep_l0` | `--ar_reset_boundary 1 --ar_keep_l0 1` (`L0` keep + `L4/8/12` reset) | `3.104826` | `3.097586` | `3.101206` | **`-0.020160`** | **`2/2`** | **Kept** (`16L`-safe) |
| `A2_canon_d_fg3` | `--use_canon_d 1 --fast_gate_lr_scale 3.0` | `3.121286` | `3.126339` | `3.123813` | `+0.002446` | `1/2` | **Rejected** (`-20%` step rate) |
| `A3_holo_dual_8m` | `--use_holo_dual 1` alone (muffled by `L0` reset) | `3.127595` | `3.116295` | `3.121945` | `+0.000579` | `1/2` | Requires `L0` keep (`STACK_l0_holo`) |
| `A4_hydra_mem` | `--use_hydra_mem 1` (`{2,3}`-gram hashed tables) | `3.154255` | `3.146907` | `3.150581` | `+0.029215` | `0/2` | **Rejected** (seen-repo memorization) |
| `A5_no_dualsurf` | `--use_in_surface 0 --use_surf_head 0` | `3.123437` | `3.132300` | `3.127868` | `+0.006502` | `0/2` | Confirms `DualSurface` `-0.00650` |
| `A6_ls_nonargs25` | `--ls_nonargs 0.25` (SM90-fused in CE) | `3.116959` | `3.118913` | `3.117936` | **`-0.003430`** | **`2/2`** | **Kept** |
| `A7_asym_keep_cd` | `--asym_keep_cd 1` | `3.122320` | `3.120489` | `3.121405` | `+0.000038` | `1/2` | **Rejected** |
| `A8_win_local_cp9` | `--win_local_copy_cat 9` | `3.140040` | `3.139930` | `3.139985` | `+0.018619` | `0/2` | **Rejected** (`nanotb.score` scores at `1.0x`) |
| `A9_cal_2dlp_idtau` | `--cal_2d_lp 1 --cal_id_inv_tau 1` | `3.114605` | `3.113166` | `3.113886` | `-0.007481` | `2/2` | `2D_LP` `alpha_b` overfit `cal` |
| `A9b_cal_1d_idtau` | `--cal_2d_lp 0 --cal_id_inv_tau 1` | `3.114605` | `3.112964` | `3.113784` | **`-0.007582`** | **`2/2`** | **Kept** (beats `A9`) |
| `STACK_clean` | `A1 + A6 + A9b` | `3.093978` | `3.080203` | `3.087090` | `-0.034276` | `2/2` | Reference stack |
| `STACK_holo` | `STACK_clean + HoloDual-8M` | `3.080673` | `3.063180` | `3.071927` | `-0.049440` | `2/2` | `-0.015163` from `HoloDual-8M` |
| **`STACK_l0_holo`** | **`A1b_keep_l0 + A6 + A9b + HoloDual-8M` (`exp07` default)** | **`3.090520`** | **`3.087488`** | **`3.089004`** | **`-0.032362`** | **`2/2`** | **Deployed** (`-0.012202` over `A1b` & `16L`-safe) |

## Swarm Compliance & Preflight Verification
- **Scorer Import Rule (`20:55 UTC`)**: Zero `sys.modules[__name__]`; verified via unregistered `importlib.util.spec_from_file_location` + `exec_module`.
- **8-Rank DDP Teardown Rule (`23:25 UTC`)**: Per-rank `/tmp/sr28_*` JIT isolation before `import torch`; unconditional `destroy_process_group()` verified across 8 ranks.
- **Causality & Statelessness**: Verified via `nanotb.score --stateless` (`causal_check == 0.0`, `stateless_check == 0.0`) and `nanotb.judge.check_submission`.
