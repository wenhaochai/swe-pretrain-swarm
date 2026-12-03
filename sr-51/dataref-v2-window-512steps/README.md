# Persistence of v2 two-window selection at 512 optimizer updates
Builds-on: sr-51/dataref-v2-depth12-newpanel@2022949b1.

Issue 60781e9. Four fresh fits, stock vs two-window v2 at seeds 10/11, disjoint TRAIN panel. Keep the 12-layer D64 model, T256/B2, tokenizer settings, extra disabled and scorer. Run to 512 completed updates/262144 tokens each rather than 128. Check saved config, tokenizer bytes and per-repo sample coverage against the short-horizon experiment. Require both within-horizon selector-minus-stock deltas strictly negative; report each, mean and paired conditional repo interval. This tests persistence under a larger fixed step budget. It is not a continuation, a slope estimate, an H100 throughput test, or a new official archive.
