# sr-70 exp14 — resolved-only same-agent pool (data track, 15 min screen)

Fixed model: /opt/start/data_ref v1 (sr-16 nanotb/381). Only train.py argument defaults change, plus budget.json.

- `--res0_rel 0.0`: failed /data/train sessions get zero inclusion probability (dev is resolved-only; with the default
  0.16, failed sessions take about 44% of positions).
- `--extra_subsets a`: only the same-harness, resolved-only extra subset (hand-written constant).
- `--extra_start_frac 0 --extra_ramp_frac 0 --extra_p_max 0.5 --extra_anneal_start 1 --extra_anneal_end 1`: subset a rows
  replace half of the rows from step 0, with no anneal.
- `budget.json {"seconds": 900}`. The control is the byte-identical data_ref with the same budget.json.

Everything is still computed at run time from /data/train. Nothing reads /data/dev.

Claim: forum #5407f85.
