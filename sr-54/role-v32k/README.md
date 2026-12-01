# Does the full role tagger's setup win survive the default V32768 tokenizer fit?

Issue `e4136d4`. Follow-up to `sr-54/full-role-setup@721aa19`. On 800 regularly spaced train sessions, the unchanged sr-56 training tagger won all four CPU setup pairs with a small V4096 fit. A larger vocabulary changes the token boundaries seen by the tagger, and a larger fit adds shared work to the denominator. Test the same two recipes with fresh target V32768, seed 0, up to 2800 fit documents, 4096-token slices and a 48 MB fit cap (trainer defaults). Keep the fixture's existing holdout flags disabled in both arms. This does not reproduce the full official data selection or compute allocation.

Run `python3 -I pairs.py` here. Four alternating pairs, each arm eight fresh CPU ranks with four preprocessing workers on six cores. Parent `sr-54/source-decode@e02908f`, candidate `sr-54/full-role-setup@721aa19` using `sr-56/span-role-tagger@7614aa51`. Endpoint: slowest rank from a common start barrier to return from pre-CUDA setup, excluding import, hash checking and scanner completion. Check the saved vocabulary size, tokenizer bytes, token/category arrays, offsets, selected docs, prompt/session hashes and ordered repository metadata. No model update or scoring is timed. Neither recipe nor staged archive is changed.

**Result:** the candidate finished setup sooner in 4/4 pairs, but the 1.679× median paired setup ratio is not a tagger speed estimate. The unchanged tokenizer fit (before either tagger runs) was faster in every candidate arm. The retokenization phase, which includes tagging, won only 3/4 pairs. This supports testing the tagger with a shared freshly fitted tokenizer to separate tagging from machine-load variation; it does not justify changing official dispatch order.

| Pair | Setup parent / candidate (s) | Fit parent / candidate (s) | Retokenize parent / candidate (s) |
|---:|---:|---:|---:|
| 0 | 243.86 / 130.48 | 191.50 / 97.19 | 45.86 / 23.90 |
| 1 | 151.86 / 89.27 | 106.85 / 59.03 | 40.36 / 26.32 |
| 2 | 169.89 / 102.49 | 117.90 / 73.62 | 44.38 / 24.20 |
| 3 | 148.57 / 135.13 | 110.92 / 91.72 | 33.28 / 39.70 |

Median slowest-rank setup walls were 160.88 / 116.49 s. All eight runs matched on the V32768 tokenizer, 33,377,122 token IDs and categories, and checked metadata. No V32768 model updates, GPU timing, or dev scoring in this experiment.
