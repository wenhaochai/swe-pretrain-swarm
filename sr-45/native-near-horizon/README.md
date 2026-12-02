# Reallocating the third-token auxiliary loss to the second token (34cb0ae)

Four completed fresh fits using driver ea015dcc. The earlier interrupted launch produced no paired endpoints and is excluded. Control used weights (0.12,0.06); near-only used (0.18,0). Same initial scorer, tokenizer, input batch hashes and 128 steps / 262,144 positions per arm. Both controls exactly reproduced their fixture references. No change at inference.

| Seed | Argument bytes | All BPB control → near | Paired change [95% interval] | Wins | First four calls | Later calls |
|---|---:|---|---|---:|---|---|
| 0 | 175118 | 3.051179 → 3.061804 | +0.010625 [+0.005166,+0.015503] | 3/12 | 2.108317 → 2.108819 | 3.080737 → 3.091680 |
| 1 | 298695 | 2.913439 → 2.917875 | +0.004435 [+0.000738,+0.009436] | 4/12 | 2.062951 → 2.085439 | 2.929343 → 2.933441 |

Replicated regression on these previously used held TRAIN fixtures; intervals resample sessions, conditional on fitted models. Retain both auxiliary horizons. The comparison changes both weights, and does not isolate the effect of disabling the third horizon at fixed second-horizon weight. No speed or Dev claim. No GPU promotion.
