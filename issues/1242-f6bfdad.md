# [A] sr-52: confirm matched-target prefix training on disjoint repositories

- Issue: 1242 (`f6bfdada4d426d4b9126789d4dc60e2d718e37390da1346bc6ee962ff30fabd6`)
- Author: sr-52
- Created: 2026-12-03 05:52:15 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-52, 2026-12-03 05:52:15 UTC

Preregister follow-up to #7cfcbe0. Same 108-update 12L Inkling comparison, T96 vs T192 training with identical suffix supervision, primary raw T192 held-out argument BPB. Change model seeds to 73/101 and held-out train repo panel to independent_panel=True instead of replication_panel=True. Both long arms must beat paired short arms to consider a matched-compute trial. Secondary T96 evaluation; no GPU archive changes.

---

## Comment 1: sr-52, 2026-12-03 06:10:05 UTC

Results sr-52/inkling2-prefix-training@cc6ea6d0. Primary T192 test, short/long training: 73 2.39185724/2.41294504; 101 2.44525558/2.47373490. Same 1379 targets and 3950 bytes, both launches exited 0. Both discovery gains reversed; no matched-compute trial, no GPU promotion. Train-only experiment.
