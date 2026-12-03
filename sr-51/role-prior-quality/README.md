# Role-weighted prior: paired quality screen in the actual trainer

Builds-on: sr-51/role-prior-bridge@7d7144b45. Two fixed seeds (2/3), one CPU rank per fit, six-layer D48 one-pass Inkling, V512, T256, batch 2, 128 updates, no SWA. Same actual trainer for both arms except the role-prior port. Keep MTP, alternate labels and role schedules; fit each tokenizer from scratch. Fit on a pinned local TRAIN-only 24-document fixture with internal holdout. Small scale limits extrapolation. Fit scope, fixed update count, tokenizer equality, unchanged saved prior, and repository disjointness are checked; all four fits start from scratch. No built-in validation sentinel is accepted as evidence.

External measurement uses the previously frozen 48-repository TRAIN panel from the prior-bridge replication. It is disjoint from this fixture but not new to the research program. Per seed, sample up to 32 argument-token positions per document, share exact positions across arms, score with the unchanged checkpoint loader, use half-overlap 256-token windows, expand sampled bits to estimated document totals and divide by actual argument bytes. Both paired byte-weighted deltas must be negative. Report conditional paired repository bootstrap as descriptive, even if the two-seed decision fails. Do not tune or claim an official improvement from this test. This branch does not modify the official job 1 archive.

Run `python -IB quality.py prepare NEW_OUT FIXTURE PRIOR_PANEL_JSON`, `train OUT SEED control|bridge` four times, `pair OUT SEED` twice, then `report OUT`.

## Result: do not promote the role-weighted port

| Seed | Control | Role prior | Difference in pooled BPB | Repos improved |
|---|---:|---:|---:|---:|
| 2 | 4.110149 | 4.108129 | −0.002020 | 29/48 |
| 3 | 4.176008 | 4.193934 | +0.017926 | 26/48 |

Mean change +0.007953 held-TRAIN argument BPB; descriptive paired-repository 95% interval [−0.023829,+0.040306]. Each seed scored 1,536 sampled targets on the same 1,013,743 argument bytes, with equal saved priors and tokenizers within each pair. Repository win counts are unweighted; the pooled BPB criterion failed at seed 3. Do not advance or retune on this panel. The earlier unweighted proxy gain did not replicate under this actual-trainer test; this design does not isolate why. Scoring used the offset-array adapter fix; a wall timeout retained the complete seed-2 pair, and only seed 3 was rescored, with no retraining.
