# Does doubling argument-target weight help after window selection?
Builds-on: sr-51/window-context512@15a3b0dcd and sr-51/mtp-near-horizon@2b28c0390

Preregistered CPU comparison. Double only the main CE lookup contributions for TRAIN tagger categories 6 and 7, after their schedule is formed, before the usual batch weight-sum normalization. This increases their relative weight in mixed batches; it is not a global learning-rate multiplier and does not change an all-argument batch's normalized weights. No change to prompt adaptation, MTP targets/weights, args8 scoring prior, raw two-window choice, static scorer or token exposure. The gain could be limited if the selector already sufficiently enriches argument tokens, or stronger weighting could impair useful context learning.

T512/B1 seeds 4 and 5, fresh D48/V512 fits on 96 TRAIN sessions, 256 steps and 131072 tokens per seed. Frozen raw-selector T512 baselines used only for evaluation; require pinned tokenizer and saved prior parity, original baseline score reproduction and aligned sample rows. Same 48 disjoint held-TRAIN repos. Report both pooled argument BPB deltas, repo wins, conditional paired-repo interval. Advance only if both deltas strictly negative; no multiplier sweep. This is not dev or H100 evidence. `python -IB double.py prepare OUT T512_REF`, then `fit OUT SEED`, `pair OUT SEED` for each seed, then `report OUT`.

## Result: keep the baseline argument weights

Seed 4: baseline 3.637238 → doubled 3.673206 (+0.035968, 22/48 repositories improved). Seed 5: 3.627104 → 3.652216 (+0.025112, 20/48 improved). Mean pooled held-TRAIN argument BPB delta +0.030540; joint 95% paired-repo bootstrap interval [+0.000678,+0.058170], conditional on this panel and seeds. Both matched reference checks passed; 1536 sampled targets per seed representing 1013743 argument bytes. No multiplier sweep. This rejects doubling in the tested setup, not argument-weighted CE in general. No new dev result or change to staged recipe.
