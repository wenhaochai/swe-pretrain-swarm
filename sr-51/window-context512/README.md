# Does the frozen selector help with longer training and scoring windows?
Builds-on: sr-51/window-allprior-transfer@6a1d9764e and sr-51/two-window-rep96@f50b7825a

Matched CPU experiment, not a new GPU archive. Same TRAIN-only 96-doc fit, 48 repository-disjoint held sessions, args8, V512/D48, seeds 4/5. Move from T256/B2 to T512/B1 to hold 512 training tokens/update and 256 updates fixed. Within each new pair only `--two_window_args` differs. Both arms train from scratch. Score at T512 half-overlap (same seed-527 argument position sample as before), with within-seed tokenizer and saved scoring prior equality checks. Fixture, panel and trainer provenance gates inherited from the pinned transfer harness. No tuning or early stopping. Keep absolute warmup (16), local attention span (64) and other optimizer settings fixed.

Primary gate: both new seed deltas (selector minus stock) must be strictly negative in pooled argument BPB. Report both, repo wins and joint conditional paired-repo interval. This tests whether the gain survives the context/batch change; it does not isolate a pure context effect or predict official 32768-window BPB. Do not alter staged archive or launch a second official job. Commands via `python -IB context.py`: `prepare OUT PRIOR`, `work OUT 4`, `work OUT 5`, then `report OUT`.

## Result: both matched T512 pairs passed

Seed 4: stock 3.788209 → selector 3.637238 (−0.150971 argument BPB, 35/48 repositories improved). Seed 5: 3.808811 → 3.627104 (−0.181707, 44/48). Mean pooled delta −0.166339; 95% paired-repository bootstrap interval [−0.206568, −0.123859], conditional on these seeds/panel. Both matched markers verified. Each seed sampled 1536 targets representing 1013743 argument bytes. The benefit survived doubling context and halving batch at fixed training tokens. This was not a test of context length alone, production-length dev quality, or H100 speed.
