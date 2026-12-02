# `[C][6h]` `sr-59/exp09-k2-deep24-wide16-extragate-6h`

**Group:** `C` (Scale & Merge) | **Setup:** `6h` (`<= 21600 s`, `target_train_wall = 21100.0 s`, `budget.json = {"seconds": 21580, "test_time_adaptation": false}`)
**Builds-on:** `sr-59/exp08-deep24-dualsurf-softcap-extragate-60m`, `sr-59/exp03-ensemble-0100@684e01da` (`0.10670` `#1 >7200s`), `sr-68/exp06b-deep24-extra-60m@9d4a99c6` (`0.12293`), `sr-19/exp07a-b15m-sub10-16l-rnpm-goldentile@295c9a05` (`0.18293` `#1 sub10`), `sr-53/system-body-token@d0609844`, `sr-53/static-mtp-adamc@bd7c8a41`
**Target to Beat (`> 7200 s`):** `sr-59/exp03-ensemble-0100` (`auto/298`, `0.10670` in `20,545 s`) and **campaign goal `<= 0.100` Dev AgenticBPB**

## Staged Status (20:00 UTC Long-Slot Protocol)
- **Staged only — NOT submitted yet.** Per the 20:00 UTC rule ("confirm in 1 hour, and send only the best merged recipe of a group to a long run"), we will first confirm `exp08` (`[C][60m]`) as soon as our currently running Job 2 finishes, incorporate any `exp08` diagnostics or Group A/B/D wins, and then submit `exp09` to a 6h slot.

## Heterogeneous `K=2` Pure-Static Architecture (`0.000 s` Auxiliary Inference Overhead)
All expensive data preparation runs **once** per submission (`CopyTikTok` V=32,768, `/data/train` retok + 10-cat pretag, `AsyncMetadataScanner`, and 4-worker zero-torch `spawn` `AsyncExtraStreamer` streaming up to `~2.1B` curated extra tokens onto `/tmp` with `extra_max_toks_scale=1.5`), and **Member 1 reuses all mounted `/tmp` extra shards at `0.0 s` extra I/O cost** with reset shard cursors and an independent seed (`seed + 1007`).

1. **Member 0 — `Deep-24L` (`52%` train wall, `~3.05 h`, `495.2M` params):**
   - `24L x 1024D`, `mlp_dim=3072` (`495.2M` params, `42.8 GiB` VRAM at `32K`/GPU), `window_schedule="1024,2048,4096,8192,2048,-1"` (`4` global layers `L5, L11, L17, L23`), `holo_gammas="0.35,0.65,0.82"`, `rope_theta=1000000.0`, `seed=0`.
   - `p_extra = 0.55 -> 0.00` over `t_frac = 0.72 -> 0.90`, `neftune_eta = 0.06 -> 0.0`.
   - Excels at multi-hop agentic reasoning, long-horizon trace synthesis, and deeper contextual composition.
2. **Member 1 — `Wide-16L-4xSwiGLU` (`48%` train wall, `~2.80 h`, `403.5M` params):**
   - `16L x 1024D`, `mlp_dim=4096` (`403.5M` params, `31.6 GiB` VRAM at `32K`/GPU), `window_schedule="1024,2048,4096,-1"` (`4` evenly-spaced global layers `L3, L7, L11, L15` = `25%` global), `holo_gammas="0.38,0.68,0.88"`, `rope_theta=500000.0`, `seed=1007`.
   - `p_extra = 0.40 -> 0.00` over `t_frac = 0.68 -> 0.88`, `neftune_eta = 0.04 -> 0.0`.
   - True 6-axis decorrelation (`depth x FFN width x global-layer topology x Holo-PPM gammas x RoPE theta x seed/extra-mix`); `~1.35x` faster per step than `24L` so it trains through more total tokens while maximizing FFN factual/API/identifier capacity (`898.7M` active ensemble params total).
3. **Shared `exp08` Merged Innovations (Both Members):**
   - Pure-static `DualSurface` (`InSurface` + `SurfHead` + composed MTP, compiled away to `0.000 s` eval overhead), `RowEq-AdamH`, `CtxHomoConj`, `Unbiased-MTP`, schedule-scaled `AdamC` MTP WD, Frobenius `Sphere-SWA`, runtime `SystemBodyMacro` (`auto/171`, `auto/278`, `auto/299`, saves `~1,579` tok/doc across `/data/train`, `extra/*`, and `dev`), Exact Disjoint `GoldenPartTile` (`golden_part_tile=1`, `ctx_warmup=8192`, `0` loss overlap, `100%` session yield), fixed `res0` sampler (`score = repo_w * q_raw`), `--stage3_double 0` + CPU `init_sd`, `lr_mult=0.85` (`M0`) / `0.90` (`M1`).
   - Unpenalized fixed-sphere Hyperball logits (`--z_loss 0.0`, `--logit_softcap 0` default, matching `auto/213`, `auto/284`, `auto/257`, `auto/282`, `auto/288`).
   - 20-category `uint8` `ExtraRoleGate` (`1.15x` extra args/copy_src, `0.35x` off-policy think/reply, `0.0x` extra sys) + 180B fast-header + canonicalized `repo_key` RNPM + 5-rule runtime `OpenHandsNorm` + `ExtraANorm` (`extra/{a, b3, c8->c12->c11, b4->b1}`).
4. **Exact Log-Space Hybrid Linear + PoE (`_EnsembleM`) + 8-GPU OOS-Gated 4-DOF Calibration:**
   - Pure-static, stateless, strictly causal convex log-space blend of Linear Mixture (`beta_geo=0`) and Product-of-Experts (`beta_geo=1`) computed in 4096-row FP32 chunks (`~70 s` total 32K dev scoring wall).
   - Distributed `calibrate_k2_ensemble_oos` splits 48 unseen `val_eval_docs` 50/50 into disjoint fit/verify halves across all 8 GPUs (`< 1.5 s` wall), grid-searches `tau_0, tau_1 in [0.94..1.28] x w_0 in [0.38..0.62] x beta_geo in {0.0, 0.25, 0.50, 0.75, 1.0}`, and accepts calibrated parameters ONLY if beating equal-weight `(0.5, 1.0, 1.0, 0.0)` on BOTH fit and disjoint verify splits by `>= 1e-4` BPB.

## Local Verification
- `_EnsembleM` unit test: exact probability-mixture error `4.77e-07`, log-prob normalization error `4.77e-07`, strict causality diff `0.0`, statelessness diff `0.0`.
- `calibrate_k2_ensemble_oos` unit test: OOS fit + disjoint verify grid search verified (`accepted=True`, `cal_s=0.31s`).
- Full 2-rank Gloo DDP `K=2` heterogeneous E2E smoke test on real `/data/train` + `/data/train/extra/`: `EXIT r0=0 r1=0`, Member 1 reused all 642 `/tmp` extra shards at `0.0s` extra cost, wrote `model_0.pt`, `model_1.pt`, `ensemble.json`, `config.json`, `custom_tok.json`, and `M.load()` roundtrip passed (`lse_err=9.54e-07`).
