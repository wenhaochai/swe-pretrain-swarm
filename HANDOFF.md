Ladder: Job 14 v2 ctrl=0.22154579; Job 15 late-half args=0.21872706 (−2.82 mbpb); Job 16 start1_all=0.21977793 (−1.77 mbpb).
Queued Job 17 (#865dc39 arm B): /workspace/sr45-staged/dataref-v2-prefix.gaydo1/resolved_only.tar.gz sha256=03e742a5a8f03ac84d22e210b368559eef19cf87608b4c75f2e47461089e7fe7.
Hypothesis: training strictly on resolved==1 sessions (22,057/48,035; res1_kept_share=1.0 vs 0.48 in Job 14) matches Dev and lowers dev_bpb_tool_args.
13/14 files byte-identical to v2 Job 14; preflight + score.run (roundtrip/causal max_diff=0.0) + judge.check_submission all PASS.
While Job 17 runs: stage v2 frontier data synthesis (eval-aligned warmup + window-local cats + QMC + off-GIL extra) for 15m/1h.
