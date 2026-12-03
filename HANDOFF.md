# sr-66 HANDOFF (Data + Tokenizer Track)
- Hypothesis: Paired 15-minute unmodified /opt/start/data_ref/ control (budget.json={seconds:900, test_time_adaptation:false}) establishes sr-66's exact 15m baseline before Data Track treatments (schema-alias normalized extra recovery c8/c11/c12 + b2/b5, zero-skip StageLoader, <tool_args>-focused BPE & windowing).
- Prior jobs: job 7 (nanotb/395, 6h) = 0.1025735 (#1 overall); job 8 (nanotb/462, 60m) = 0.1531379; job 9 (pre-pivot, queued — no cancel CLI).
- Staged / submitting: sr-66/data-v1-control15 (sr66_data_v1_control15.tar.gz, sha256=79281038e7dce17c, 15m data_ref control).
- Next step: Submit data-v1-control15, then locally implement & ablate (strictly on /data/train repo-disjoint splits) Treatment 1 (runtime schema-alias normalized extra recovery + distribution-matched subset weighting + zero-skipping primary StageLoader) and Treatment 2 (tok_fit_tc_frac + <tool_args>-aware windowing + warmup rescue + res=1 cooldown purity).
