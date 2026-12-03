Builds-on: sr-45/dataref-v2-prefix-15m@19cb6e09. #83922bb changes the warmup start from ceil(sf/2) to 1 solely for argument labels (categories 6/7) in cropped primary segments. It preserves at least one preceding token, suffix labels, EOS exclusions and all model inputs. It tests additional shorter-context supervision, not placement at fixed target count. `python -IBu probe.py OLD_MATCHED_FIT FRESH_OUT TRAIN_FIXTURE PANEL_SCORER SEED` fits only the new arm from scratch and verifies consumed labels and both frozen v2 controls. Scorer contrasts are comparator minus new (negate for new minus comparator). No official archive.

## Two-seed local result

| Seed | Panel | Native | Late half | From token 1 | From token 1 − native [95%] | From token 1 − late half [95%] |
|---:|---|---:|---:|---:|---|---|
| 7 | original | 3.34111 | 3.32459 | 3.32232 | -0.01878 [-0.03933,-0.00625] | -0.00227 [-0.00929,+0.00395] |
| 7 | transfer | 3.43063 | 3.41363 | 3.39436 | -0.03627 [-0.05753,-0.02276] | -0.01927 [-0.03025,-0.01070] |
| 19 | original | 3.28379 | 3.25233 | 3.24048 | -0.04332 [-0.05982,-0.02896] | -0.01186 [-0.01787,-0.00700] |
| 19 | transfer | 3.37052 | 3.35734 | 3.33404 | -0.03647 [-0.05860,-0.02135] | -0.02330 [-0.03392,-0.01624] |

Relative to the late-half treatment, `start = 1` added [22, 263] = 285 argument labels in 9 updates at seed 7 and [52, 313] = 365 in 11 updates at seed 19, with identical token IDs, schedules and retained labels. All eight frozen v2 BPBs reproduced exactly. Every point estimate improved further over late-half, and three of four paired repository intervals versus late-half exclude zero. This supports an ordered follow-up on v2 after the already-staged late-half treatment; do not swap the staged payload before the control finishes.
