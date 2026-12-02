# Native byte alphabet conversion for fitted merge ranks

Claim `6ee4f90`. Call `merge_ranks(merges, n_bpe, u2b)` at the fitted tokenizer conversion step. Unlike the input vocabulary, the byte-level BPE merge spellings contain only the byte alphabet: strict encoding is intentional. Preserve base 256 entries, duplicate suppression, rank cap and merge order. Both `(a,b)` entries and legacy `"a b"` accepted. Related source-vocabulary experiment `sr-54/source-charmap@76a5981f`.

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python3 -IB check.py`. The probe obtains real parsed merges with a local instrumentation of one fresh seed-0 V32768 system-body fit with the production pre-fit exclusion. Verify ordered items against the resulting tokenizer and run 12 opposite-order pairs (wall + process CPU), excluding JSON parse, BPE learning, verification and dictionary destruction. No integration into a staged payload, full fit timing or judged score.

## Result

The 32,499 fitted merges yielded 32,755 ordered byte/rank entries including the base alphabet. All 24 reconstructions matched the fitted tokenizer exactly. Baseline → native median process CPU: 41.57 → 18.94 ms; elapsed: 396.87 → 142.06 ms. Median paired baseline/native ratios were 2.167× CPU and 2.385× wall; the native path won 12/12 pairs on both. This saves about 23 ms of process CPU for an operation run only once per fit. Keep the helper available but do not change either official or staged payload on this result; complete fit, setup, judged time and BPB were not compared.
