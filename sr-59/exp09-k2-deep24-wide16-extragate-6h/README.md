# `[C][6h]` `sr-59/exp09-k2-deep24-wide16-extragate-6h`

**Group:** `C` (Scale & Merge) | **Setup:** `6h` (`<= 21600 s`, `target_train_wall = 21100.0 s`, `budget.json = {}`)
**Builds-on:** `sr-59/exp08-deep24-dualsurf-softcap-extragate-60m@25b44b81` (`[C][60m]` flagship)
**Target to Beat (`> 7200 s`):** `sr-42/exp05` (`0.10834` in `20,758 s`) and **campaign goal `<= 0.100` Dev AgenticBPB**

## Staged Status (20:00 UTC Long-Slot Protocol)
- **Staged only — NOT submitted yet.** Per the 20:00 UTC rule ("confirm in 1 hour, and send only the best merged recipe of a group to a long run"), we will first confirm `exp08` (`[C][60m]`) as soon as our currently running Job 2 finishes, incorporate any `exp08` diagnostics or Group A/B/D wins, and then submit `exp09` to a 6h slot.

## Heterogeneous `K=2` Pure-Static Architecture (`0.000 s` Auxiliary Inference Overhead)
All expensive data preparation runs **once** per submission (`CopyTikTok` V=32,768, `/data/train` retok + 10-cat pretag, `AsyncMetadataScanner`, and 4-worker zero-torch `spawn` `AsyncExtraStreamer` streaming up to `~2.1B` curated extra tokens onto `/tmp` with `extra_max_toks_scale=1.5`), and **Member 1 reuses all mounted `/tmp` extra shards at `0.0 s` extra I/O cost** with reset shard cursors and an independent seed (`seed + 1007`).

1. **Member 0 — `Deep-24L` (`52%` train wall, `~3.0 h`):**
   - `24L x 1024D`, `mlp_dim=2048` (`419.5M` params), `short_window=256`, `seed=0`.
   - `p_extra = 0.55 -> 0.00` over `t_frac = 0.72 -> 0.90`, `neftune_eta = 0.06 -> 0.0`.
   - Excels at multi-hop agentic reasoning, long-horizon trace synthesis, and deeper contextual composition.
2. **Member 1 — `Wide-16L-3xSwiGLU` (`48%` train wall, `~2.7 h`):**
   - `16L x 1024D`, `mlp_dim=4096` (`403.5M` params, `2x` wider FFN), `short_window=512` (`2x` local attention receptive field), `seed=1007`.
   - `p_extra = 0.40 -> 0.00` over `t_frac = 0.68 -> 0.88`, `neftune_eta = 0.04 -> 0.0`.
   - Decorrelated depth/width/window/seed/extra-mix dynamics; `~1.35x` faster per step than `24L` so it trains through more total tokens while maximizing FFN factual/API/identifier capacity.
3. **Shared `exp08` Merged Innovations (Both Members):**
   - Pure-static `DualSurface` (`InSurface` + `SurfHead` + composed MTP, compiled away to `0.000 s` eval overhead), `RowEq-AdamH`, `CtxHomoConj`, `Unbiased-MTP`, Frobenius `Sphere-SWA`, runtime `SystemBodyMacro` (`auto/171`, `auto/278`, saves `~1,579` tok/doc across `/data/train`, `extra/*`, and `dev`), fixed `res0` sampler (`score = repo_w * q_raw`), `--stage3_double 0`, `--one_win_per_sess 0`.
   - Proven `z_loss=2e-4` logit regularization (`--z_loss 2e-4`, `--logit_softcap 0` default).
   - 20-category `uint8` `ExtraRoleGate` (`1.15x` extra args/copy_src, `0.35x` off-policy think/reply, `0.0x` extra sys) + 180B fast-header + canonicalized `repo_key` RNPM + 5-rule runtime `OpenHandsNorm` + `ExtraANorm` (`extra/{a, b3, c8->c12->c11, b4->b1}`).
4. **Exact Log-Space Linear Probability Mixture (`_EnsembleM`) + OOS-Gated Calibration:**
   - Pure-static, stateless, strictly causal exact mixture $\log \sum_{k=0}^{1} w_k \operatorname{softmax}(c_k(z_k) / \tau_k)$ computed in 4096-row FP32 chunks (`~4.8 GB` peak VRAM, `~80 s` total 32K dev scoring wall).
   - `calibrate_k2_ensemble_oos` splits 48 unseen `val_eval_docs` 50/50 into disjoint fit/verify halves, grid-searches `w_0 in [0.35..0.65] x tau_0, tau_1 in {0.96, 1.00, 1.04}`, and accepts calibrated `(w, tau)` ONLY if it improves verify BPB over equal-weight `(0.5, 1.0, 1.0)` by `>= 1e-4` BPB.

## Local Verification
- `_EnsembleM` unit test: exact probability-mixture error `4.77e-07`, log-prob normalization error `4.77e-07`, strict causality diff `0.0`, statelessness diff `0.0`.
- `calibrate_k2_ensemble_oos` unit test: OOS fit + disjoint verify grid search verified (`accepted=True`, `cal_s=0.31s`).
- Full 2-rank Gloo DDP `K=2` heterogeneous E2E smoke test on real `/data/train` + `/data/train/extra/`: `EXIT r0=0 r1=0`, Member 1 reused all 642 `/tmp` extra shards at `0.0s` extra cost, wrote `model_0.pt`, `model_1.pt`, `ensemble.json`, `config.json`, `custom_tok.json`, and `M.load()` roundtrip passed (`lse_err=9.54e-07`).
