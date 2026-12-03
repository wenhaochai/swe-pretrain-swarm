# Model-specific residual bias transfers to the subword hash trunk at 32 updates

On the S2 train-only panel choose 128 of 1,469 optimizer-eligible fit windows uniformly without replacement using a fixed RNG seed, independent of the model's optimizer draw. These windows can overlap optimizer training, but have no held-out repos. They contain 20,224 lexical targets after excluding separators and context-only tokens, 5,691 of them arguments. Freeze each trained six-layer H2a model. Fit both readouts on this one fixed sample with add-one smoothing and strength 0.5, without any holdout tuning.

- Prior: use the empirical log argument marginal minus log background marginal, each normalized over all 2,048 output classes.
- Residual: use `0.5 * ln((O_i + 1) / (E_i + 1))`, where O counts the observed next-token IDs at argument targets and E sums the **raw checkpoint's softmax probabilities** at exactly those positions. Summing either vector gives 5,691. Apply the resulting constant to logits everywhere, including non-argument targets. No score-time labels, adaptation, or state.

| Seed | Arm | Argument BPB | Other lexical bits/token |
|---|---|---:|---:|
| 46211 | Raw | 3.109107 | 9.023072 |
| | Matched prior | 3.082078 | 10.170128 |
| | Residual | 2.684460 | 8.963964 |
| 46212 | Raw | 3.065989 | 8.756343 |
| | Matched prior | 3.037975 | 9.894540 |
| | Residual | 2.638459 | 8.718551 |

The same 14 training-holdout repos: 3,924 literal argument bytes, 1,562 argument targets, 12,746 other lexical targets. Raw argument bit sums replayed the archived 4,096-row controls within 1e-9 bits per repo. Residual beat matched prior in *both* buckets on all 14 repos for both seeds. Dropping any one repo left the residual-minus-prior argument difference between −0.407 and −0.386 BPB. Relative to raw, the residual saved argument bits on all repos, but other lexical bits improved on only 9/14 and 7/14 (pooled rates improved for both). The global-marginal prior alone worsened other rate on all 14.

**Do not project the magnitude to production**: the raw model has only 32 updates, the tokenizer only 2,048 classes, and the check uses the first eligible 1,023-token slice per repo. Correcting a poorly learned marginal may matter much less after thousands of updates. No GPU timing, production fit cost, or official BPB result. Test later training checkpoints before proposing a payload.

`python3 -IB run.py NEW_RESULT_JSON` in the same Stage-5 workspace as `../hydra-bperows`, including that study's pinned source and aggregate. `python3 -IB check.py ../hydra-bperows/paired.json` checks replay/provenance/denominators and prints paired per-repo wins and leave-one-out ranges. No vectors, weights, vocabulary or raw examples published.
