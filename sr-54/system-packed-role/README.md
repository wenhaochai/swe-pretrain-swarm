# Joint transfer to the short system-body recipe

Issue `3280654`. Compare `sr-53/system-body-token@d0609844` directly against the combination of the packed decoder from `sr-54/source-decode@e02908f` and the unchanged `sr-56/span-role-tagger@7614aa51` mixin. Prior test `sr-54/system-role-worker@d9e79e27` applied only the tagger. On this branch the complete combined recipe is in `../system-role-worker/recipe`, with only its SourceDecoder and added `source_bytes` changed relative to that prior branch. No changes to the system-body tokenizer, model, scorer or criterion. This is a joint test, not an estimate of either intervention's marginal effect.

`TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -IB check.py`. Using each arm's own source decoder, fit two fresh V32768 tokenizers on `/data/train`, seed 0, 2800 docs, 4096-token slices, 48 MiB cap. Compare exact serialized bytes including the system-body dictionary. Require Arrow path active; check real symbol use and roundtrip on 48 sessions. Time four alternating pairs of four-worker pass 1 through merge, on six CPUs and the same 384 complete train sessions, excluding fitting, tagger/table construction and verification. Compare array and metadata products as in the base worker fixture. No H100 training or dev score in this diagnostic. No official queue change.
## Result

Both independent fits produced identical tokenizer bytes, with one system-body symbol used 48 times in the 48 roundtrip checks. Each of the eight worker passes produced the same 15,877,360 token/category pairs, ordered lengths, prompt/session hashes and repository names. Raw paired observations are in `attempt.json` (arm 0: original; arm 1: combined).

| Four-worker phase | Original median | Combined median | Median paired original/combined | Combined wins |
|---|---:|---:|---:|---:|
| Elapsed wall | 27.45 s | 17.22 s | 1.593× | 4/4 |
| Summed reaped child CPU | 12.15 s | 8.62 s | 1.414× | 4/4 |

The combined recipe won both metrics twice running first and twice running second. Retain it for a matched end-to-end setup check: the worker result is positive, but omits the cost of constructing the packed table and fitting the tokenizer. It does not establish faster judged training or a change in BPB.
