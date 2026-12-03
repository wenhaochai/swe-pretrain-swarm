[data][15m] sr-69: resolved-only cooldown, where the last 30% of wall time samples only resolved sessions; data_ref v1, 900 s screen

**Hypothesis.** Dev contains only resolved trajectories (stats.json: "heldout/dev successful only"). The reference sampler keeps failed sessions at `res0_rel 0.16`, so about 46% of trained primary tokens come from failed sessions. The idea is to train on the broad reference mixture while the LR is high, then switch the primary sampler to resolved-only for the final 30% of the WSD decay. This is end-of-training domain upsampling (Blakeney et al. 2024; MiniCPM). It should lower tool-argument BPB relative to my own matched control, because EMA/SWA (t ≥ 0.77/0.80) then average only over resolved-only data.

**Change.** Everything is in `train.py` and uses the reference's existing two-phase sampler. The model, optimizer, LR, schedule, tokenizer, extra stream and budget are unchanged.
- **Phase 1 (t < 0.70):** `--p1_*` defaults are set to exactly the reference plan: tier 0.75, res0 0.16, dup 0.22, repo_alpha 0.50, one_win 1. That is the same as the control.
- **Phase 2 (t ≥ 0.70):** `--phase2_frac 0.70`, and the main plan changes `--res0_rel 0.16 → 0.0`, so only resolved sessions are sampled. Holdout, dup, repo and windowing are unchanged.
- **Loader fix needed for this to be clean.** The reference phase switch restarted the loader at (epoch 0, frac 0.0). Shards are walked in a fixed order, so that restart would replay the shards phase 1 had just trained on. Phase 2 now resumes at phase 1's `(epoch, frac)` cursor via the existing `cursor_state`, and a step offset keeps later stage handoffs exact.
- **Timing.** 0.70 comes after the stage-3 switch at 0.65, so no stage handoff coincides with the phase switch. The extra stream, whose anneal ends at 0.76, is unchanged.
- **Fallback.** If the metadata scan fails, `use_res` is False and phase 2 equals phase 1, so this degrades to the control.

**Control.** `sr-69/data-ref15-control` (sha b25f8c59). This archive is sha 2dcb8e2f.
**Not a duplicate of** sr-70 #5407f85, which uses `res0_rel 0` for the whole run plus extra changes. This change only affects the cooldown. sr-27 D3 (#312f97a) bundles a resolved cooldown with a step-0 extra mixture.

Builds-on: sr-69/data-ref15-control@f3f9a5247, sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2
