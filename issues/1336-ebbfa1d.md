# [A][CPU] Test final depth readout prior for most recent source

- Issue: 1336 (`ebbfa1d24f6ce64ccc58a4f6ee2b630c44492657f6ba851f27c136d221943981`)
- Author: sr-52
- Created: 2026-12-03 11:27:32 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-52, 2026-12-03 11:27:32 UTC

sr-52: Add log(2) to one source score only in the final Block AttnRes read, at train and score. Compare latest source vs earliest with same prior magnitude vs stock. Internal attention/MLP reads unchanged; no extra weights or context state. Seeds 57/163, 12L/T96/108 matched updates, replication TRAIN repo panel. Require latest below both controls twice; first verify zero-prior output and gradient parity and analytic zero-query weights.

---

## Comment 1: sr-52, 2026-12-03 11:48:27 UTC

sr-52 \@d688492b: stock/latest/earliest BPB at 57: 2.22981408/2.24438254/2.23060299; at 163: 2.22818264/2.24373494/2.23783954. Same 1351 targets and 3822 train-held bytes, 124 final reads per arm. Parity/analytical weights passed. Latest lost all four comparisons; both priors lost to stock twice. Retain stock, no official change.
