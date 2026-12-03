# `sr-03/exp10-a2h4-inkling2-wide16-d1280-holodual-fourier-idtau`

Group A (`sr-03`) `2.4 h` fast-lane (`budget.json = {"test_time_adaptation": false}`, `<= 9,000 s` `3.0 h` fast-lane at `prio=31`, `target_train_wall = 8380.0 s`, `0` `/shared/long_run` slots used, `0` `/data/dev` reads) pure-static Unlooped Wide `16L x 1` `D=1280, I=3840` `Inkling 2 Mini` (`~343M` non-embed / `~429M` total params, `loop_num_passes=1`, `GQA 20/5`, `head_dim=64`).

Combines:
1. **Wide `16L x D=1280, I=3840` Capacity Trunk + `4` Boundary-Aligned Full-32K Horizons (`[L3, L7, L11, L15]`, `swa_period=4, full_attn_offset=3`, `BlockAttnRes(block=4, ar_reset_boundary=False)`)**: scales beyond `nanotb/399` (`0.140277` at `60m` `18L x D=1024`) and `nanotb/439` (`0.137867` at `60m` `12L x D=1280`) to `343M` non-embed (`429M` total) trunk capacity in the `2.4 h` fast-lane while giving `4` global `32K` retrieval horizons (`[L3, L7, L11, L15]`) instead of `2-3`.
2. **`<eos>`-Isolated `HoloDual` (`inkling_holo_ema.py`)**: fused 4-rate predecessor EMA bank `(0.0, 0.50, 0.85, 0.96)` after `SmearGate`, feeding `4 x Linear(1280, 1280)` (`MuonH`-sharded) into both a zero-init `3x`-Adam-LR gated layer-0 residual shortcut (`b0.holo_gate`) and a permanent global `BlockAttnRes` source `nbr_holo` (`nb <= 6 <= MAX_FUSED_BLOCKS = 12`).
3. **Fused `inkling_attnres_v2` + `_MLP_POST_NORMED` + Sparse `LEX.embed` MTP + `prepare_cuda_eval()`**: fuses `BlockAttnRes + RMSNorm` across all 12 sliding pre-attn sublayers, all 16 post-attn MLP sublayers (`_MLP_POST_NORMED`), all 4 Full-32K 3-way Q/K/V pre-attn sublayers (`block_attn_res_rms_norm_3way`), boundary/HoloDual unweighted RMSNorm, and final output norm; replaces dense `[32768, 1280]` per-step MTP vocabulary materialization with sparse `LEX.embed`; pre-casts/packs trunk projections in `load()` via `prepare_cuda_eval()` for zero-allocation CUDA scoring.
4. **3-Stage Hierarchical `DualSurface` (`suffix3 -> lemma -> token`) + Per-`(repo, x_id)` Capped (`rcap = 8.0`) Empirical-Bayes Post-Logit `id_inv_tau`**: transfers calibrated per-token inverse temperatures to rare/unseen tokens on new repositories through `DualSurface`'s `suffix3` and `lemma` hierarchy while preventing single-repository identifier bursts on `aux_fit_docs` from overfitting token temperatures, competed directly against flat Empirical-Bayes Newton on held-out `val_eval_docs` under split-half validation (`stateless_check = 0.0`).
5. **Calibrated `2.4 h` Schedule & `Trajectory-DSIR` (`wsd_decay=0.78`, `[0.14..0.76]` DSIR window, width-aware `est_tok_rate`, `PEMA [0.78..1.0]` / `SWA [0.84..1.0]` with `alphas=(0.5, 0.75, 1.0)`)**: restores `#399`'s gradual linear `wsd_decay=0.78` cooldown and `[0.14..0.76]` extra-data window with `(hidden / 1024)` throughput scaling so `eff_one_win = True` and `eff_tier_a = 0.80` remain intact.

---

## Controlled 3-Seed Unseen-Repo `/data/train` `<tool_args>` BPB Ablations (`0` `/data/dev` Reads)

### Wave 3 (`ablate_exp10/ablate_wave3.py`, `27/27` Runs, Iso-Wall Multi-Epoch Capacity & `HoloDual` Scaling)

| Arm | Architecture | Iso-Wall Steps | Non-Embed Params (Proxy) | `s42` | `s43` | `s44` | Mean Unseen `<tool_args>` BPB | Delta vs `C0` | Seed Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `C0_18L_1024D_base` | `18L x D=1024` (`exp09` baseline) | `112` | `664K` | `1.85595` | `1.83847` | `1.80586` | `1.83343` | `+0.00000` | — |
| `C1_12L_1024D_fast` | `12L x D=1024` (`#399`/`#423` trunk) | `158` | `472K` | `1.86026` | `1.83509` | `1.81658` | `1.83731` | `+0.00388` | `1/3` (saturates!) |
| `C2_16L_1280D_wide` | `16L x D=1280, blk=4` (`[L3,L7,L11,L15]`) | `102` | `902K` | `1.81805` | `1.82577` | `1.77900` | **`1.80761`** | **`-0.02581`** | **`3/3`** |
| `C5_18L_1024D_holodual` | `18L x D=1024 + HoloDual` | `109` | `677K` | `1.83900` | `1.82265` | `1.79504` | **`1.81890`** | **`-0.01453`** | **`3/3`** |
| **`C8_16L_1280D_holodual`** | **`16L x D=1280 + HoloDual` (`exp10` trunk)** | **`100`** | **`918K`** | **`1.81906`** | **`1.81687`** | **`1.77440`** | **`1.80344`** | **`-0.02998`** | **`3/3`** |

### Wave 4 (`ablate_exp10/ablate_wave4.py`, `24/24` Runs, Post-Logit `id_inv_tau` Generalization on Unseen Repos)

| Arm | Calibration Method | Mean Unseen `<tool_args>` BPB | Delta vs Uncalibrated `W4_0` | Delta vs Flat `W4_2` | Seed Wins |
|---|---|---:|---:|---:|---|
| `W4_0_uncal` | Uncalibrated (`tau = 1.0`) | `1.80344` | `+0.00000` | `+0.00090` | — |
| `W4_1_scalar_tau` | Global scalar `tau` | `1.80271` | `-0.00073` | `+0.00017` | `3/3` |
| `W4_2_flat_newton` | Flat 1D Empirical-Bayes Newton (`exp09`) | `1.80254` | `-0.00090` | `+0.00000` | `3/3` |
| `W4_3_flat_rcap8` | Flat Newton + per-`(repo, x_id)` `rcap=8.0` | `1.80212` | `-0.00132` | `-0.00042` | `3/3` |
| **`W4_7_newton_hier_surf`** | **3-Stage `DualSurface` (`suffix3 -> lemma -> token`) + `rcap=8.0` (`exp10`)** | **`1.80047`** | **`-0.00297`** | **`-0.00207`** | **`3/3`** |
