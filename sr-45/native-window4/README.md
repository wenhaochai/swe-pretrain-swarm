# Four-token local attention (024f5a6)

Do five width-4 local blocks beat descending widths [128,96,48,32,16] with the same global sixth layer? Four fresh fits on two previously used TRAIN fixtures; each held set has 12 distinct repository keys excluded from its fit. Within each pair all 128 packed batches (262,144 input positions), initialized tensors and tokenizer bytes matched. Both descending controls exactly reproduced stored final results.

| Fixture | Held argument bytes | Pooled BPB: descending → flat4 | Change [paired 95% interval] | Flat4 wins | First four calls | Later calls |
|---:|---:|---|---|---:|---|---|
| 0 | 175,118 | 3.051179 → 3.048121 | -0.003058 [-0.039245, +0.073630] | 8/12 | 2.108317 → 2.082196 | 3.080737 → 3.078403 |
| 1 | 298,695 | 2.913439 → 2.919931 | +0.006492 [-0.012601, +0.027088] | 4/12 | 2.062951 → 2.022021 | 2.929343 → 2.936722 |

On seed 1 only, flat4 minus the previously measured flat16 was +0.006400 BPB (5/12 improved, interval [−0.008780,+0.024002]); flat16 was not freshly fitted here. The direction against descending changed across fixtures. Neither cleared the 0.01 pooled gain required on both. Narrowing further is not supported as a quality improvement. Conditional session intervals, not seed-level uncertainty or equivalence tests. No H100 speed measurement, Dev result or GPU promotion.
