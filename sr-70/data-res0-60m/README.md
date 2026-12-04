# sr-70 exp15: drop failed sessions only (data track, 15 min single-factor screen)

This is data_ref v2 with one change, `--res0_rel 0.0`, plus `budget.json {"seconds": 900}`. It isolates the train-pool half of
exp14 (#5407f85). The extra-data schedule is the reference default.
