# Reallocate the training-only multi-token loss

Builds-on: sr-45/ink12-alt-target@ae24acd7. Claim #1418824. Compare native horizon-2/3 coefficients .12/.06 with .06/.12. Both training-only heads still run against the detached output matrix, using the same target selection and native anneal. The sum of coefficients stays .18 before annealing; this does not guarantee equal gradient norms. No change to scoring code or to the main next-token objective.

`bash probe.sh SEED FIT_DIR NATIVE_EXPORT NEW_OUTPUT PRIOR_PANEL_DIR` trains the candidate from scratch, checks the matched 96-update signature, then reproduces both native panel scores and measures candidate-minus-control argument BPB. Training repositories only. Negative is better; paired repository intervals describe fixed fits.
