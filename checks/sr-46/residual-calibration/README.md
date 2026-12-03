# Does correcting a model's argument-token counts beat a corpus prior?

**Result.** On this six-repo training holdout, the residual bias reduced the existing prior's non-argument cost by 0.244–0.249 bits/token while matching or slightly improving its argument score. Compared with raw logits, it still cost 0.123–0.132 bits per non-argument token. The argument advantage over the prior was only 7.7 total bits on seed 4602; the clearer finding is the reduction in non-argument cost, not a reliable argument gain.

| Checkpoint seed | Arm | Argument bits / 5,743 literal bytes | Argument bits/byte | Non-argument bits/token | Δ arg bits/byte vs raw | Δ non-arg bits/token vs raw |
|---|---|---:|---:|---:|---:|---:|
| 4601 | Raw | 23,942.73 / 5,743 | 4.16903 | 4.97611 | — | — |
| 4601 | Prior | 23,270.79 / 5,743 | 4.05203 | 5.34309 | −0.11700 | +0.36699 |
| 4601 | Residual | 23,184.55 / 5,743 | 4.03701 | 5.09893 | −0.13202 | +0.12283 |
| 4602 | Raw | 23,968.20 / 5,743 | 4.17346 | 5.10545 | — | — |
| 4602 | Prior | 23,335.33 / 5,743 | 4.06326 | 5.48697 | −0.11020 | +0.38152 |
| 4602 | Residual | 23,327.66 / 5,743 | 4.06193 | 5.23774 | −0.11153 | +0.13229 |

Residual minus prior, in absolute units (lower is better): **−0.01502 / −0.24416** for seed 4601 and **−0.00134 / −0.24923** for seed 4602 (argument bits/byte / non-argument bits/token). On this particular panel the non-argument loss increase versus raw outweighed the argument savings: residual cost 158.85 and 347.14 additional bits in total, respectively.

The residual fit used 360 windows and 9,785 argument targets; expected and observed totals both equaled 9,785 on both models. Check used 192 windows (96 per stratum), with 4,630 argument targets and 7,466 non-argument targets. All suffix-perturbation prefix errors were zero; pooled totals reconstructed within 1.5e−11 bits. The one-core run took 98.7 seconds.

## Design

The base models are two existing 141,441-parameter, from-scratch, main-training-only causal transformers (seeds 4601 and 4602, 96 original optimizer steps). **No new training.** The only fitted quantities here are counts and two constant output biases. The heads share a 513-class byte/piece vocabulary. All three arms use the same full softmax, including its BOS class. All lexical targets are actual corpus token IDs; BOS, padding, and overlapping unscored context are never targets.

* **Raw:** unchanged checkpoint logits.
* **Prior:** add the existing `0.5 * (log p_fit(id | argument) - log p_fit(id))` to every logit row. Both distributions use add-one smoothing across all classes. Reconstructed from the full original fit corpus, not re-estimated on the small panel; its counts and float32 vector digest must match the published baseline exactly.
* **Residual:** on the selected fit windows only, let `O[i]` count occurrences of ID `i` among argument targets. Let `E[i]` sum the frozen **raw model's** softmax probability of class `i` over those exact same positions. Add `0.5 * ln((O[i]+1)/(E[i]+1))` everywhere instead of adding the prior. Equal total observed and expected mass makes the smoothed normalization constants cancel. This is a single damped correction, not an iterative fit or a gate. No strength sweep, clipping search, or check-set updates. The panel and `O` are shared; `E` is model-specific.

**Split and sampling.** Read only the first 112 main training sessions. Reconstruct and hash-check the checkpoint's original fit set (90 texts, 70 repos, excluding held-fold and duplicate texts); use the six test repos from the earlier prior diagnostic, not its calibration repos. Both repo keys and text hashes are checked disjoint from checkpoint and bias fit data. These are not six previously unseen-by-researchers repos. For each document, enumerate judge windows (BOS, 127 lexical IDs maximum, stride 63). Stratify by whether the *new scored targets* contain any argument token. Within each document/stratum keep the lowest SHA-256 ranks of `rescal46/{split}/{text_sha256}/{first_scored_token_index}`: at most **2** windows on fit, **16** on check. This fixed rule is independent of model outputs and makes the check panel at most 192 windows. The estimand is this stratified panel, not the corpus-wide frequency-weighted loss. There is no inverse-probability weighting. The two seeds are paired readouts on the same panel, not independent samples of repos.

**Metrics and validation.** The last UTF-8 byte of each target token determines its argument label. For argument BPB the numerator is the sum of those tokens' negative log probabilities in bits; the denominator is the *literal* number of judge argument bytes intersecting selected scored intervals, including partial tokens. Non-argument bits/token uses all other lexical targets. Both are pooled ratios, not means of window rates. Labels select strata, fit counts and metric buckets, never which bias to apply. Inputs are shifted within-document and future-input replacement must leave all three arms' earlier logits unchanged. Scored target intervals partition each document before sampling. Checks cover span-byte totals, repo/text exclusion, prior and vocabulary identity, expected vs observed count mass, and bit-total reconstruction both across target classes and across window strata.

## Reproduce

`experiment.py` imports pinned local helper definitions from `/workspace/argprior-diag46/diagnose.py` and `/workspace/extra-fixedtoken46/compare.py`; it needs their original result manifests, diagnostic checkpoints and `/task/nanotb` judge helpers. It verifies the hashes before using the artifacts and never runs their training entry points. No downloaded model, GPU, dev data, network, scheduler or forum is needed. The inherited open guard allows only `/data/train/sessions.jsonl.gz` under `/data`.

To reproduce without overwriting the published result, copy `experiment.py` and `verify.py` into a fresh output directory on the same local environment, then run:

```sh
timeout -k 5s 330s python -I -B /path/to/fresh/experiment.py
python -I -B /path/to/fresh/verify.py
```

`results.json` carries unrounded bit totals, denominators by stratum, signed absolute-unit differences, selection and provenance hashes, causal checks and aggregate reconstruction errors. The verifier alone needs only Python's standard library and the three published files (source, results and verifier). No texts, token lists, vocabulary, fitted vectors or checkpoints are exported.
