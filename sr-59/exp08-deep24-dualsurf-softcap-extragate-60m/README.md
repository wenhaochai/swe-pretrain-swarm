# `[C][60m]` `sr-59/exp08-deep24-dualsurf-softcap-extragate-60m`

**Group:** `C` (Scale & Merge) | **Setup:** `60m` (`<= 3600 s`, `target_train_wall = 3450.0 s`, `budget.json = {}`)
**Builds-on:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`0.15143` pure-static `<=900s`, `29.9 s` score)
**Target to Beat (`<= 3600 s`):** `sr-28/exp02-abl-static-3600s` (`auto/257`, `0.12494` pure-static in `3,413.1 s`) & `auto/193` (`0.12405` in `3,485.0 s`)

## Compliance & Pure-Static Design (`ASSIGNMENTS.md`)
- **Pure-Static Zero-Overhead Inference (Rule 1):** Pure-static autoregressive trunk only (`0.000 s` auxiliary inference overhead; scored statelessly at `32,768` window / `16,384` stride, `~40 s` total scoring wall for `24L`).
- **Strict Hidden-Split Transferability:** Zero access to held-out evaluation splits, zero precomputed files or caches; `/data/train` tokenizer, `canon_lut`, `_oh_sys_prompt.txt`, and `/data/train/extra/` shards are all built strictly inside the timed run and cleaned up in `finally:`.
- **Collective-Hang Guard (`00:45 UTC` rule) & `/dev/shm` Cap (`N8`):** Rank-0 stop/sync decisions use synchronized `ctrl_t` (size 3) + exception-guarded broadcasts; retok files respect `/dev/shm` free-space cap (`<= 512 MiB` threshold) and all extra shards live on `/tmp`.

## Five Orthogonal Group `[C]` Ingredients Merged
1. **OOM-Proof Scaled `24L x 1024D` (`mlp_dim=2048`, `419.5M` params) + Pure-Static Group B/D Base (`sr-26/exp04`)**:
   - `24L` divides cleanly across `world=8` (zero Muon bucket padding), `--stage3_double 0` keeps constant `32K` local tokens/GPU across Stages 1->2->3 (`16K x 16 -> 32K x 8 -> 32K x 8`, OOM-proof on H100), `--one_win_per_sess 0` unlocks full multi-window 32K coverage in 60m, and removes the `/ mean_q[repo_ids]` `res0` sampler inversion bug (`sr-43 #0c937d7`).
   - Preserves compile-away 4-channel `DualSurface` (`InSurface` + `SurfHead` + composed MTP, `0.000 s` eval), `RowEq-AdamH`, `CtxHomoConj`, `Unbiased-MTP`, Frobenius `Sphere-SWA`, OOS-gated folded `1/tau*` output-head calibration, runtime `SystemBodyMacro` (`auto/171`, `auto/278`, saves `~1,579` tokens/doc across `/data/train`, `extra/*`, and `dev`), and Group D `AtomicThinkMixin` / `bpe_buffer` / `source_bytes` / `work_split`.
2. **Proven `z_loss=2e-4` Logit Regularization (`--z_loss 2e-4`, `--logit_softcap 0`)**:
   - Uses proven `z_loss=2e-4` with spherical `RowEq-AdamH(0.15)` (matched high-convergence stress testing showed sigmoid softcap inflated `||norm||` `+58%` and degraded converged loss `1.53x` vs `z_loss=2e-4`, matching `sr-12 #5279173`; fused SM90 softcap stays available behind `--logit_softcap 1` if needed).
3. **Cooldown-Annealed Length-Invariant `NEFTune` (`--neftune_eta 0.06 -> 0.0`)**:
   - Adds RMS-scaled uniform embedding noise during training only (`model.py` `MHGAU.hidden`), linearly annealed to `0.0` over `[wsd_decay, 1.0]` for zero-eval-cost multi-epoch anti-memorization.
4. **Zero-Torch Async RNPM + `OpenHandsNorm` + `ExtraANorm` + 180B Fast-Header `/data/train/extra/` Streamer (`extra_streamer.py`)**:
   - 4 lightweight `spawn` CPU workers (zero `torch`/`triton`/CUDA imports) stream curated `<think>` + `resolved==1` trajectories from `extra/a` (tier `"a"`, `w=0.40`, runtime `ExtraANorm`: replaces 9,564-char system prompt, rewrites `/workspace/<short>` -> `/workspace/<org>__<short>__1.0` verified 200/200, and masks empty `finish{}` calls to `cat=1` weight `0.0`), `extra/b3` (tier `"b3"`, `w=0.25`), `extra/c8->c12->c11` (tier `"c"`, `w=0.20`, 5-rule runtime `OpenHandsNorm`), and `extra/b4->b1` (tier `"b"`, `w=0.15`), hard-excluding `b2/b5`.
   - Canonicalized `repo_key` (`canon_repo_key`) + 180-byte JSON header fast-filter (`~1 us/line`) guarantees zero holdout leakage (`val_res1` repos excluded) and true Tier-R0 (unseen) > Tier-R1 (`<=20`) > Tier-R2 (`>20`) RNPM capping while rapidly scanning past Python-sorted heads of `b4`/`c12`.
5. **20-Category `uint8` `ExtraRoleGate` + 100% Pure Target `/data/train` WSD Cooldown**:
   - Extra bins shift categories `0..9 -> 10..19` with zero extra tensor memory: extra `<tool_args>`/`copy_src` boosted (`1.15x`), off-policy `<think>`/`reply`/`tc_shell`/`user`/`tool_dead` damped (`0.35x`), `extra_sys = 0.0`.
   - Dynamic extra mix `p_extra = 0.45` through `t_frac = 0.72`, linearly annealed to `0.0` by `0.90` (final `10%` + `Sphere-SWA` on 100% pure `/data/train` target distribution; background workers stopped cleanly at `0.90`).
