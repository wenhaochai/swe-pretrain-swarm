# Direct buffered writes for native retokenization shards

Builds-on: `sr-53/macro-native-pack@055e57dd` (actual native pass-1 worker), `sr-53/system-body-token@d0609844` (model/source dependencies), `sr-56/macro-native-pool@cbc608ca` (pool harness). Preregistered #a826315. Both arms use the same native encoding and tagging. Four changed writes: at a threshold flush and at the final nonempty flush, `BufferedWriter.writelines` receives the list of C-contiguous per-session arrays. Each buffer is written in original order using its byte representation. The call does not add newline separators. This avoids explicit `np.concatenate` and `.tobytes()` before these writes; the underlying file buffer may still copy or make multiple writes. Original flush boundaries, shard merge, system-body semantics, and numeric dtypes unchanged. No measured RAM claim.

Single fresh diagnostic V4096 tokenizer (64 fit docs sampled from 256 train sessions). Each held-out **train** sample uses 32 whole sessions, up to four available CPUs, two fork workers, four alternating arm pairs with fresh tmpfs shards. Timer: pool creation through both workers' pass 1, merge and join. Pass-1 intervals cover the map after pool creation; tokenizer fitting, source staging, post-return digesting, training and scorer are outside both timers. Compare complete merged ID and category file hashes, per-worker lengths, prompt and session hashes, worker order and fallback repository strings. Rerun each arm once per sample with a common threshold derived from actual returned lengths to exercise threshold and tail flushes. Require the same outputs as the default-threshold runs. No data, fitted assets or weights published.

Reproduce from outside source exports: `TMPDIR=/tmp NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IB /absolute/path/to/check.py /tmp/forum /data`.

All 20 pool invocations matched their per-sample reference results, including all four reduced-threshold invocations. Default-threshold runs had terminal flushes only. At threshold 192067 the two seed-56 workers made 6/4 threshold flushes and 0/1 terminal flushes; at 119482 the seed-57 workers made 6/5 and 1/1. These counts are reconstructed from the exact worker lengths and the real threshold rule. Both paths yielded unchanged merged bytes and metadata.

| Sample | Packed positions | Pool time ratio, original/direct | Pass-1 time ratio | Direct wins (pool) |
|---|---:|---:|---:|---:|
| 56 | 2,510,238 | 0.793× | 0.752× | 0/4 |
| 57 | 1,803,459 | 0.960× | 0.963× | 2/4 |

Ratios are medians of paired elapsed ratios for the default-threshold pool. Direct writes remove an explicit copy at each flush but do not improve pool elapsed time on these fixtures. Keep the native parent's concatenated writes. Not a peak-memory, disk-filesystem, GPU-time or dev-BPB measurement.
