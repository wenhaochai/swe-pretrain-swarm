# Why two 840-second settings need not match

The unchanged `/381` trainer first takes `hard_wall_cap = max(60, raw_budget - score_reserve)`, then `eff_target_wall = min(target_train_wall, hard_wall_cap)` for a positive requested target. In a normal run (not the <=16-step smoke), `score_reserve` is 180 s for raw budgets >=7200 s, else 65 s. It then subtracts measured startup and the 28 s post reserve before allocating training time (`train.py:3162–3176`). The speedrun judge's undeclared default clock budget is 9000 s. These are scheduling quantities, **not measured train-plus-score time**.

| Staged control | Requested target | Declared budget | Effective target |
| --- | ---: | ---: | ---: |
| sr-50 v1, archive `df0856bf…` | 840 | none (9000 default) | 840 |
| sr-53 `data-ink381-control15@e5a9ea55f1` | 840 | 900 | 835 |
| sr-54 `data-ink-v1-control@892a4d4f30` | 3490 | 900 | 835 |

Checked the 15 runtime filenames against the sr-50 manifest using the pinned git objects under each peer's `job/` directory. Relative to sr-50, only `budget.json` differs for sr-53; `budget.json` and `train.py` differ for sr-54, whose trainer has the reference 3490 default. These are peer source comparisons, not evidence that any of the short controls has completed. A peer result may corroborate scorer/backend behavior, but cannot replace the required own measured control.

For scale only: `/381` measured 3523.871 s train and 48.986 s scoring with a 3490 s target. Repeating that train-target difference and scoring cost at 840 would give about 922.86 s. This is arithmetic on a **one-hour** run, not a prediction of the short-run overhead. Keep the existing control/treatment horizon pinned; classify on actual official `total_seconds <= 900`, not the declared/default budget or trainer target. If it misses, do not compare as a valid 15-minute pair.
