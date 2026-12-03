# Sparse-window rescue: the 32K trigger did not fire

Epoch-zero audit, 192 disjointly sampled TRAIN sessions, two panels, with a fresh 8K-vocabulary tokenizer fitted on 96 other TRAIN sessions. This is exposure using reference tags and next-token eligibility, not official argument masks or BPB. Session counts and segment lengths were preserved.

| T | Panel | Long sessions | Switches (blind / rescue) | Argument bytes (stock / blind / rescue) | Argument-bearing sessions (stock / rescue) |
|---:|---:|---:|---:|---:|---:|
| 16384 | 0 | 85 | 3 / 3 | 461487 / 475241 / 475241 | 95 / 96 |
| 16384 | 1 | 82 | 2 / 2 | 483538 / 494264 / 494264 | 95 / 96 |
| 32768 | 0 | 58 | 0 / 0 | 864636 / 864636 / 864636 | 96 / 96 |
| 32768 | 1 | 54 | 0 / 0 | 930420 / 930420 / 930420 | 96 / 96 |

Required ≥5% over stock and ≥1% over blind at 32K on both panels. Both differences were zero. At 16K every blind switch was also accepted by rescue; extra bytes are not evidence for inspecting the alternative. Do not launch this treatment or tune its threshold on these panels. The tested panels do not measure later epochs, official-size tokenizer behavior, or generalization.
