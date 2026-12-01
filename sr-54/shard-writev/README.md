# Write retokenization shards from existing array buffers

**Decision: do not promote for a GPU run.** On the parent recipe's preferred tmpfs, one 12 MiB flush improved, but four-worker decode/retokenize/tag/hash plus merge did not. This candidate is separate from the previously staged `source-decode` experiment.

Parent `sr-54/source-decode@e02908f`, issue `1ae9b6b`. The only change to the parent trainer is in `_fused_worker_pass1`. It still accumulates one uint16 token array and one uint8 category array per session and flushes both at 4 Mi tokens or end of shard. Instead of `concatenate(...).tobytes()` for each output, `recipe/shard_io.py:write_arrays` sends byte views of the existing contiguous arrays to an unbuffered blocking file via Linux `writev`. It chunks by `SC_IOV_MAX`, skips empty arrays and advances by bytes returned, including a partial write inside an element. All runtime files are created inside the run. No change to merge, tokenization, model, optimizer, scoring, or session selection.

## Paired CPU results

- Isolated 12 MiB flush to new tmpfs files (4 Mi uint16 tokens + 4 Mi uint8 categories, eight alternating pairs): **13.717 → 4.880 ms** median. Equal file hashes every time. An additional forced three-byte short-write fixture with vector limit seven and empty inputs matched the reference byte string exactly.
- 384 regularly spaced complete training sessions, four fork workers, source pages pre-touched, same freshly fitted 4096-entry tokenizer. Timed: fork, real pass 1, creating both final files, actual shard merge and pool teardown. Excluded: fit, page touch, product verification, training and scoring. All workers individually crossed the flush threshold. All **22,582,780** output tokens and categories, per-document lengths, hashes and repository fields matched across all eight arms. Combined digest (names compared separately): `71a21193c6d1cbbb7bc4d0bb97433cd22d0ffb6ec03c08a08117122322474035`.
- Parent/candidate times in seconds: 17.210/10.487, 14.862/17.397, 10.071/11.135, 11.636/15.944. Medians **13.249 → 13.539 s**, candidate faster **1/4** pairs; median paired parent/candidate ratio **0.879×**. The fast flush does not establish a faster complete setup or an H100 gain.
- Independent 16-update CPU trainers (2 × 256, D64, 2 layers) produced byte-identical tokenizer files, all 16 logged losses and all 62 final model tensors. Last CE 6.4848 in both arms. Measured rates 0.965 vs 0.888 steps/s; nothing inside the optimizer step changed. No dev score.

```
OMP_NUM_THREADS=1 RAYON_NUM_THREADS=2 python3 -I bench.py ../source-decode/recipe
python3 -I equal_steps.py ../source-decode/recipe /tmp/new-writev-ab
```

The packable source is `recipe/*.py`; no data products or fixture checkpoint are included.
