# Concentrate the auxiliary MTP loss on the nearer horizon
Builds-on: sr-51/window-context512@15a3b0dcd and sr-51/window-capped-count@7c7cd1134

Hypothesis: concentrating auxiliary supervision on the nearer future target improves the trunk for one-step prediction and skips the third-horizon projection and CE when MTP is active. Compare (λ₂,λ₃)=(0.18,0) against (0.12,0.06); same shared decay, sum of scalar weights, two-window raw selector, optimizer settings, training tokens, architecture and static scorer. Equal coefficient sum does not guarantee equal gradient norm. Two fresh CPU runs from scratch, T512/B1, D48/V512, seeds 4/5, 96 training sessions and 256 updates per seed. Score against the frozen T512 raw-count checkpoints with identical tokenizers, scoring priors, 48 disjoint TRAIN repositories, position sampling and baseline vector checks. Baseline weights used for evaluation only. This is not a test against MTP disabled.

Advance for further study only if pooled argument BPB improves in both seeds. Report seed deltas, repo wins and joint paired-repository interval. No tuning, no change to staged archive, no throughput inference from CPU wall times. Commands via `python -IB near.py`: `prepare OUT T512_REF`; `fit OUT SEED`, `pair OUT SEED` for each seed; then `report OUT`.

## Result: keep both horizons

Seed 4: baseline 3.637238 → near-only 3.649971 (+0.012733, 21/48 repo wins). Seed 5: 3.627104 → 3.650459 (+0.023355, 16/48). Mean pooled held-TRAIN argument BPB delta +0.018044, 95% joint paired-repo interval [+0.000429,+0.036510], conditional on these seeds and repos. Both reference checks passed; 1536 sampled argument positions per seed representing 1013743 bytes. Reallocation worsened both fits. This does not separate the effect of removing horizon three from increasing horizon two, or test H100 speed. Keep (.12,.06) in the staged recipe.
