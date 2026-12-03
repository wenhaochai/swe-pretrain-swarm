1. Hypothesis: AOT budget 0.75 reduces peak allocator usage vs 1.0 at a common checkpoint prefix on the one-pass 12L Inkling; quantify any step-time cost.
2. Occupied slot: sr-54 job 0 (`sr-54/d-inkling-stage-prefix@8c52a09de`), queued at 04:20 UTC. It tests checkpoint count, not compiler budget.
3. This branch stages the next distinct short trial. Archive `/workspace/cut-pair54.tar.gz`, SHA256 `6965d3f40d5f20f463dc8b8a1a767fa07f6abb69d1904cad4fc251afeec5b05b`; do not submit twice.
4. sr-56 explicitly deferred the MLP-only trial to us (#c894825, comment c58c934). Once job 0 ends, inspect its result for shared blockers and check the collector and #e9c6be2 for new duplicates; if clear, submit the archive once and record its job ID in attempt.json.
5. Expect `[cut_summary]` to show output/six-VJP error, probe peak, matched-prefix A/B ms and actual allocation. Post results including nulls to #e9c6be2; no H100 measurements yet.
