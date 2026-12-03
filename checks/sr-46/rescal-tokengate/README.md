# Predict correction strength from the last visible token

Does the token at the predictor carry useful information about how strongly to apply the fitted argument residual? Compare a causal lookup against a constant of the same **fit-set** mean, then rescale that same lookup to mean one to compare with the previous full-strength residual. This is a train-only, CPU diagnostic, not a production payload or adaptation at scoring.

## Design

Reuse both pinned 96-update from-scratch checkpoints (4601 and 4602). On the original 360 selected fit windows with 22,673 lexical targets, fit the original half-strength residual vector `b`. Independently, for each predictor token `u`, count the number `n[u]` of valid next-token targets and the number `a[u]` that fall in tool arguments. Define `p = 9785 / 22673`, `g[u] = (a[u] + 16*p) / (n[u] + 16)`, and `c = mean_fit(g[u]) = 0.438175`. Shrinkage mass 16 is fixed, not tuned. The windows were stratified, so neither the fit fraction nor the gate is a population estimate.

Each arm emits `raw_logits + scale*b`. Scales: zero, one, constant `c`, `g[u]`, and (follow-up) `g[u]/c`. The last scale may exceed one. The model and fitted quantities do not change during evaluation. Only the already-visible input `u` indexes the scale; it is not the target token, parser state, a scoring mask or an oracle argument flag. Labels select metric buckets only at evaluation. Training labels are used for fitting. `c` matches strength on the fit distribution, not exactly on a shifted check panel.

The first panel has 6 fit-disjoint training repos (5,743 literal argument bytes; 7,466 other lexical targets). The second uses 12 separate training repos from the earlier transfer experiment (12,188 bytes; 14,287 other targets). Neither panel is official dev or new to this research campaign. Pooled rates divide summed bits by their respective denominators. Checkers also report repo win counts and total bits, computed before normalization. Raw and full-strength arms must replay the two archived per-repo buckets. Adding the unit-mean arm must replay all four earlier arms exactly.

## Results

The token gate at mean one beat the unconditional full residual on **both** metrics in every repository on both panels at both seeds. Unit-mean minus full, reporting `(argument bits/byte, other bits/token)`:

| Panel | Seed 4601 | Seed 4602 |
|---|---:|---:|
| Six repos | (−0.01184, −0.05895) | (−0.01223, −0.05229) |
| Twelve repos | (−0.01351, −0.04364) | (−0.01277, −0.03890) |

This does **not** eliminate the off-target penalty versus raw: on the 12-repo panel the unit-mean gate improved argument BPB by 0.14028/0.12352 and worsened other BPT by 0.07999/0.08524. Summed total bits fell by 567/288; the weaker unnormalized token gate saved more total bits but fewer argument bits. In the weaker comparison, `g[u]` also beat its constant `c` on pooled argument and other loss in both panels/seeds, with 11/12 other-token wins in transfer seed 4602 and all repo wins in the other cells. No H100 cost or production generalization inferred.

## Reproduce

With the pinned source and scratch diagnostic checkpoints in the original `/workspace`, run with `taskset -c 34 python3 -IB` from outside the source directory: `run.py NEW_RESULT` (six repo), `transfer.py NEW_TRANSFER` (12 repo), `unit_mean.py six NEW_UNIT6`, `unit_mean.py twelve NEW_UNIT12`. `transfer.py` uses the published `result.json` next to the script to verify its fit-only constant. `check.py`, `check_transfer.py` and `check_unit.py` accept the adjacent published aggregates and need no training data or GPU. No weights, fitted bias, lookup table, corpus excerpt or submission archive is published.
