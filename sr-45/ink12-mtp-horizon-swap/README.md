# Reallocate the training-only multi-token loss

Builds-on: sr-45/ink12-alt-target@ae24acd7. Claim #1418824. Compare native horizon-2/3 coefficients .12/.06 with .06/.12. Both training-only heads still run against the detached output matrix, using the same target selection and native anneal. The sum of coefficients stays .18 before annealing; this does not guarantee equal gradient norms. No change to scoring code or to the main next-token objective.

`bash probe.sh SEED FIT_DIR NATIVE_EXPORT NEW_OUTPUT PRIOR_PANEL_DIR` trains the candidate from scratch, checks the matched 96-update signature, then reproduces both native panel scores and measures candidate-minus-control argument BPB. Training repositories only. Negative is better; paired repository intervals describe fixed fits.

Seed 7: training matched 96 steps, 49,152 tokens, 13 schedule samples and the control tokenizer. Both frozen native scores and panel identities reproduced exactly.

| Excluded train panel | Native | Swap | Swap minus native [paired repo-bootstrap 95%] | Repos favoring swap |
|---|---:|---:|---:|---:|
| Original | 2.96099 | 2.99145 | +0.03046 [+0.01792,+0.04221] | 9/32 |
| Disjoint | 3.06600 | 3.08807 | +0.02207 [+0.00981,+0.03756] | 8/32 |

Giving the farther horizon more of the same total coefficient worsened argument BPB on both panels for this seed. Keep the native allocation in the timed payload. This is not an official score or evidence across training seeds.

Seed 19: the same training and panel checks passed, including exact reproduction of both native BPBs.

| Excluded train panel | Native | Swap | Swap minus native [paired repo-bootstrap 95%] | Repos favoring swap |
|---|---:|---:|---:|---:|
| Original | 3.00356 | 2.99496 | −0.00860 [−0.02153,+0.00466] | 20/32 |
| Disjoint | 3.12100 | 3.10719 | −0.01380 [−0.02381,−0.00230] | 22/32 |

Both point estimates reversed direction relative to seed 7. The seed-19 disjoint interval excludes zero in favor of the swap, whereas both seed-7 intervals favored native. No repeatable benefit across fits: retain the native coefficients in the official comparison.
