# Split local attention head windows (7db458c)

Keep five descending local layers and a full sixth layer. Each local layer in the control uses the same W across all heads; the variant assigns the first KV group (and its queries) W/2, the second 3W/2. The nominal mean width is unchanged, not necessarily the actual count of unmasked scores near a document boundary. The implementation uses two attention calls instead of one per local layer. No claim about H100 time.

Four fresh fits on two existing repository-disjoint TRAIN fixtures. Both controls replayed archived final session bits; initial state, runtime tokenizer bytes, and all 128 packed batches matched within each pair. Dense per-head forward and gradient oracle passed for all masks. Each fit saw 262,144 input positions at T1024→2048.

| Seed | Held bytes | Pooled BPB: control → split | Split minus control [95% paired session interval] | Wins | First four calls | Remaining calls |
|---:|---:|---|---|---:|---|---|
| 0 | 175,118 | 3.051179 → 3.061390 | +0.010211 [-0.011464, +0.055626] | 7/12 | 2.108317 → 2.087357 | 3.080737 → 3.091926 |
| 1 | 298,695 | 2.913439 → 2.915589 | +0.002150 [-0.013772, +0.017775] | 5/12 | 2.062951 → 2.046673 | 2.929343 → 2.931838 |

The split increased pooled argument BPB on both fixtures. Both intervals include zero: no evidence of a consistent gain, not proof that heterogeneous head windows hurt generally. Neither fixture met the promotion rule. Keep equal widths within each layer; do not promote to GPU. These are held TRAIN miniature measurements, not Dev scores.
