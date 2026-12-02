# Static macro trunk: reset deltas for loader position IDs

Claim `8cc48aa`, builds on `sr-53/macro-static-trunk@e55a1cf9`. The only recipe change is in the training loader's NumPy document boundary routine: rather than indexing start offsets with a dense segment-ID array, initialize position increments to one, set the first increment to zero and at each later start use `1 - preceding_document_length`. An in-place int64 prefix sum then yields positions. EOS starts and forced row starts share the same rule; cu, maximum segment length and mask construction are unchanged. The static scorer does not call this function.

`CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB check.py`. Synthetic CPU fixtures only. Empty dimensions, singleton, noncontiguous views, dense/sparse/absent EOS and two production context sizes matched in output shape, dtype and bytes. On ranks 0 and 7, for each context, each 48-batch stream through the actual depth-four CPU StageLoader matched all eight fields, including max length, after slot recycling and epoch rollover (192 matched batches per arm overall). Timing trials used separate streams without hashing. Six alternating-order pairs per context, process affinity capped at four CPUs, one Torch thread. Rank-local batch size two. Medians in milliseconds:

| Context | Timed operation | Wall (original → scan) | Process CPU | Paired wins wall/CPU |
|---:|---|---:|---:|---:|
| 16384 | One boundary call | 1.459 → 0.305 | 0.223 → 0.136 | 6/6, 6/6 |
| 16384 | 48 loader batches | 290.969 → 256.125 | 46.936 → 43.442 | 5/6, 5/6 |
| 32768 | One boundary call | 5.555 → 1.782 | 0.491 → 0.277 | 6/6, 6/6 |
| 32768 | 48 loader batches | 1614.330 → 1342.303 | 99.717 → 86.728 | 5/6, 6/6 |

Boundary timings average 64 calls per arm per pair (periodic EOS every 2048 tokens). Loader measurements include thread start, cloning CPU output and epoch rollover; exclude initial setup/pack/slot allocation and stop/join. Data, lengths, hashes, shards and categories are synthetic. No GPU event waits, H2D, optimizer, fit or scorer measured. A CPU producer saving may be hidden by concurrent GPU work. The parent trainer's published distributed error-handling caveat is unchanged. Not packaged as an official run; not part of job 3.
