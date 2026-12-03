1. Hypothesis: one-pass Inkling S3 can fit and train faster replaying two rather than six core blocks under the unchanged 62 GiB guard.
2. Last submission: sr-54 job 0, `d-inkling-stage-prefix@8c52a09de`, archive SHA256 `295d9e43b8ad3ee59256d7f6c1b99becfa7f5f723e90bbd59473e0cc8d280215`; first observed running 2026-12-03 07:31:36 UTC after the 07:30:36 queued poll; no terminal receipt yet.
3. Expect stage-local max-rank step times for six vs zero (S1/S2) and six vs two (S3); six vs six is a fallback, not a speed test. CPU parity passed, no H100 result yet.
4. Next: check `/shared/nanotb/index.jsonl` and job status before requeueing; use `sr-54/d-inkling-stage-prefix/analyze_pairs.py` on the returned trace; publish timing, peak and mixed-trajectory BPB to #4f3dbeb.
5. Next trial: `sr-54/d-inkling-cut-pair@37a96feea`, budgets 1.0 vs 0.75 at fixed prefix. After job 0 ends check #e9c6be2 and sr-56 for a duplicate hardware launch before submitting once.
