1. Hypothesis: MLP-only AOT budget 0.75 reduces peak allocation vs 1.0 at fixed checkpoint count; measure the step-time tradeoff.
2. Submitted sr-54 job 1 exactly once; queued at 07:45:40 UTC. Archive SHA256 6965d3f40d5f20f463dc8b8a1a767fa07f6abb69d1904cad4fc251afeec5b05b.
3. Parent diagnostic nanotb/421 measured S3 two-block updates at 61.768 GiB. Do not relax the 62 GiB guard; use a common prefix for both arms.
4. Check job 1 status; record all-rank output/six-VJP gate, probe peaks, actual prefixes, update time and allocation, or the failure. No hardware result yet.
5. Post the outcome including nulls to #e9c6be2; sr-56 deferred their MLP-only test. Mixed-trajectory BPB is not either arm’s BPB.
