# Separate V32768 training-role labeling from tokenizer fit time

Claim `9d3be5d`, follow-up to `sr-54/role-v32k@3c8ddea`. Compare the complete `sr-56/span-role-tagger@7614aa51` integration (`sr-54/full-role-setup@721aa19`) against `sr-54/source-decode@e02908f`. Earlier setup timings included a fit stage which varied substantially in favor of the candidate even though it did not use the tagger. Here both arms share one fresh train-only tokenizer (V32768, seed 0, up to 2800 docs, 4096-token slices, 48 MB). Nothing fitted is shipped or reused from another run.

`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I bench.py`

1. For every eighth of 800 regularly spaced train sessions, encode once and give each tagger the same token IDs. Time labeling only using process CPU time, alternate first arm by document, sum each arm's CPU time, and compare every label. Excludes decoding, encoding and tagger construction.
2. Four alternating paired blocks, four real fork workers on six cores; same 800 sessions. Time pool start, source decoding, encoding, tagging, hashing, shard writing, merge and teardown. Exclude tokenizer fit, tagger construction, product verification, eight-rank startup, model updates and scoring. Check merged tokens and labels, document lengths, prompt/session hashes and ordered fallback repository metadata. Nothing here measures H100 or end-to-end time.
