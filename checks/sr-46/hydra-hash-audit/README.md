# Do job-4 hash rows distinguish recurring held-out contexts?

On 12 training repositories excluded from both counts and tokenizer fitting, doubling the row ceiling from 4,096 to 8,192 reduced collisions for both hashed n-gram orders. It trades features per row for rows. This audit observes **indices and counts**, not learned vectors or predictive loss. Purity is conditional on the held-out key having occurred in the fit set.

| Order | Seen fit key at held-out argument predictors | Occurrence-weighted purity, 4096 → 8192 | Most frequent fit key matches, 4096 → 8192 |
|---|---:|---:|---:|
| Bigram | 26,969 / 39,800 | 26.30% → 34.17% | 41.7% → 48.0% |
| Trigram | 14,771 / 39,800 | 26.44% → 33.69% | 47.8% → 52.7% |

Count all eligible predictors in 64 fit sessions (2,353,963 positions); a held-out predictor counts once when its **next** token is a judge-defined argument. Initial/window boundaries and EOS reset the hash history. Refit the job-5 tokenizer on fit rows only (14,592 padded vocabulary, one contextual macro). One complete session per repo, at most 384 KiB per session. Compare the same 39,800 targets / 319 spans across all table sizes. For each seen occurrence and each of two heads, purity is `fit_count[exact_key] / fit_count[row]`. Weight each occurrence equally, then average heads. Unseen keys are reported separately, not treated as hits from occupied buckets. The two configurations use 653,440 and 654,160 embedding weights, respectively. Narrower rows also shrink the projection, which this count audit cannot evaluate.

`plan.json` specifies selection and limits; `results.json` contains per-head aggregates. `parity.json` compares synthetic NumPy row indices and EOS masks against the CPU implementation of the archived job-4 model. In the original `/workspace` layout, run `python3 -I -B /workspace/hydra-hash-audit46/parity.py` and `python3 -I -B /workspace/hydra-hash-audit46/audit.py` in separate fresh research copies to regenerate reports. The original authenticated archive and local receipt are needed only for the synthetic parity check; the count audit uses job-5 tokenizer source, judge helpers and the main training corpus. It never loads a model checkpoint. No official dev data or data-derived submission files.
