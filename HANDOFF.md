Hypothesis #87df2fd: frozen per-input-token temperatures approximate confidence bins without scanning vocabulary logits at score time.
Last submitted: sr-52 job 0, 24-layer one-pass control b1240000; expected roughly one-hour measurement, still queued at last check.
CPU preregistration: 108 updates, seeds 42/137; 64 global pseudo-targets per ID, 31-point grid, disjoint train calibration/test repositories; no dev reads.
Test against global temperature on the replication panel; if both win, run the unchanged test on the independent initial panel before staging anything.
GPU next: verified tokenizer-only macro comparison after job 0; do not bundle this change.
