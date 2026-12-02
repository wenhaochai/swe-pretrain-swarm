# Does job 10's smaller initial attention-output scale replicate? (3417cbf)

Seed 23. TRAIN fit block [7004,7036) has 30 distinct repository keys; 12 later held sessions have distinct repository keys absent from fit. Both sets exclude all 44 prior radius fit and evaluation keys. Freshly fitted both 24-layer miniature arms. Initial tensors identical except O (exact half), runtime tokenizer identical, and all 96 packed batch hashes matched; 98,304 input positions each. Both saved scorers passed independent offsets, roundtrip, causal and repeat checks.

| Tool-argument BPB | Quarter O | Eighth O |
|---|---:|---:|
| All 171,816 bytes | 3.382066 | 3.379235 |
| First four calls | 2.552719 | 2.581082 |
| Later calls | 3.410482 | 3.406582 |

Eighth minus quarter: -0.002831 BPB, 3/12 sessions improved. Paired-session 95% interval [-0.021594, +0.011300], conditional on fits. The point estimate has the same sign as the original −0.012010, but neither the 0.01 improvement threshold nor the 8/12 breadth threshold replicated. No further promotion on this evidence. This TRAIN test does not measure 32K Dev or invalidate the already submitted job 10.

Provenance correction: a scoring-window offset overwrote the fit index in the first result metadata. All 32 actual fit rows were verified byte-for-byte against TRAIN rows 7004:7036; no fits or scores changed.
