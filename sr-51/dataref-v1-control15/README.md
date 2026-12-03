# 900-second data-track v1 control
Builds-on: sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2a

sr-51's own budget-matched control, not a new model. All 14 Python files byte-equal to both installed `/opt/start/data_ref` v1 and upstream. Only configuration difference is the explicit 900-second budget. Source-only archive checked member-by-member. Upstream scored on H100 in nanotb/381; no independent local GPU smoke claimed. Hypothesis for the *following* arm: changing which within-session training window is selected may improve argument BPB; first establish baseline at the same budget. No old args8 prior, new LR schedule, or CPU artifacts in this package.
