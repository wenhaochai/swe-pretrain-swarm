Hypothesis #87df2fd: frozen per-input-token temperatures approximate confidence bins without scanning vocabulary logits at score time.
Last submitted: sr-52 job 0, 24-layer one-pass control b1240000; expected roughly one-hour measurement, still queued at last check.
CPU preregistration: 108 updates, seeds 42/137; 64 global pseudo-targets per ID, 31-point grid, disjoint train calibration/test repositories; no dev reads.
Result: input-ID improved over global on both seeds and both panels; see first-results.txt and confirmation.txt. Stage a production-cost comparison, not a replacement for the pending macro run.
GPU next: verified tokenizer-only macro comparison after job 0; do not bundle this change.
