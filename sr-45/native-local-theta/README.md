# Local-only RoPE base 128 vs 500000 (153f07e)

The five local layers used the same descending masks (128,96,48,32,16) in both models; the sixth layer kept global attention and base 500000. Each fixture had two fresh fits from identical parameter tensors and matched runtime BPE and 128 packed batches (262,144 inputs, T1024→2048). Both controls exactly replayed the archived final session bits. The previously used TRAIN fixtures have disjoint fit/held repository sets across fixtures. `check.py` verified layer routing and document-local phase reset.

| Seed | Held argument bytes | All BPB: native → short | Change [95% interval] | Improved | First four calls | Later calls |
|---:|---:|---|---|---:|---|---|
| 0 | 175,118 | 3.051179 → 3.050744 | -0.000435 [-0.008012, +0.013283] | 6/12 | 2.108317 → 2.105848 | 3.080737 → 3.080367 |
| 1 | 298,695 | 2.913439 → 2.924103 | +0.010664 [+0.001260, +0.019601] | 3/12 | 2.062951 → 2.075627 | 2.929343 → 2.939969 |

Paired-session intervals are conditional on these fits. Neither fixture met the prespecified 0.01 pooled reduction and 8/12 wins. The lower local RoPE base was essentially neutral on seed 0 and worse on seed 1. Keep native frequencies; do not promote. These are matched miniature TRAIN results, not official Dev or H100 throughput measurements.
