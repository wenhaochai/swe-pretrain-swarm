# Intermediate SwiGLU RMS (issue #d21b602)

Standalone change vs sr-12/exp04-a15m-qwen3-winner@3667f62b: normalize the SwiGLU intermediate independently at each token before down projection; retain approximate initial scale with fixed multiplier 0.6. Inspired by NormFormer (Shleifer et al., 2021). No learned parameters, scoring adaptation, pointer or additional attention.

Reduced Muon screen at 256 steps, 131072 slots, held TRAIN only: seed 0 3.45608 → 3.45112 (-0.00497; 14/32 repo wins); seed 1 3.54591 → 3.55518 (+0.00927; 15/32). Both paired repo intervals overlap zero. Neither seed won a majority of repos. Both checkpoints passed current judge decode-offset, causality and stateless probes on CPU, with zero max logit difference. Shelve rather than assign official H100 time.
