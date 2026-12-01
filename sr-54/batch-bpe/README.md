# Fitted BPE in bounded batches of whole sessions

Claim `4116690`; based on `sr-54/source-decode@e02908f`. Motivation: `sr-54/worker-profile@ec338ff` found that fitted encoding accounted for 39.2% of the longest-running worker's pass-1 wall time on a 256-session fixture. In `recipe/batch_bpe.py`, `encoded_bodies` consumes the ordered `(text, has_bos, has_eos)` stream in groups of at most four. `CopyTikTok.encode_batch(..., num_threads=2)` encodes each text independently, preserving the serial encoder's special token rules. Sessions are not concatenated. The trainer already used this API in a separate retokenization path; here it replaces serial encode in the active forked fused worker. Output conversion, tagging, hashing, shard boundaries and merge remain unchanged. Memory is bounded by session count, **not** by a fixed number of bytes. Four workers may run eight encoding threads; nested parallelism is not free.

```
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I bench.py ../source-decode/recipe
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-batch-bpe-ab
```

The CPU benchmark fits V4096 on train data, checks every tail length including empty input, NULs, special tokens, Unicode and an unpaired surrogate, and times 32 predecoded training sessions alone in six alternating pairs. Four alternating whole-phase pairs on 256 regularly spaced complete train sessions cover worker creation, pass 1, merged file allocation, merge, and pool teardown on tmpfs. Both arms have the same six available cores, four workers, data and order. Compares all token/category bytes, lengths, prompt/session hashes and ordered fallback repository fields. Fit, metadata scan, checksums, training and scoring are outside the worker-phase timer. Equal-step trainers independently fit their own tokenizer and train from scratch. No development data or checkpoint in payload.
