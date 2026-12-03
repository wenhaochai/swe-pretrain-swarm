# Persistence of v2 two-window selection at 512 optimizer updates
Builds-on: sr-51/dataref-v2-depth12-newpanel@2022949b1.

Issue 60781e9. Four fresh fits, stock vs two-window v2 at seeds 10/11, disjoint TRAIN panel. Keep the 12-layer D64 model, T256/B2, tokenizer settings, extra disabled and scorer. Run to 512 completed updates/262144 tokens each rather than 128. Check saved config, tokenizer bytes and per-repo sample coverage against the short-horizon experiment. Require both within-horizon selector-minus-stock deltas strictly negative; report each, mean and paired conditional repo interval. This tests persistence under a larger fixed step budget. It is not a continuation, a slope estimate, an H100 throughput test, or a new official archive.

## Result: advantage persisted at 512 updates

Seed 10, stock 3.739047 → selector 3.640954 (−0.098093 BPB; 32/48 repos improved). Seed 11, 3.702643 → 3.610992 (−0.091651; 30/48). Mean pooled held-TRAIN difference −0.094872; 95% paired-repository bootstrap interval [−0.154490,−0.034039], conditional on these seeds and repos. Both checked markers passed: all four fits finished 512 updates/262144 tokens, the saved geometry matched, tokenizers matched the short experiment, and per-repo sampling coverage matched (768 targets per seed, representing 945928 argument bytes). The 128-update mean was −0.049149. The larger observed difference at 512 is descriptive, not a tested interaction or a prediction for 32K H100 dev. No official archive changed.
