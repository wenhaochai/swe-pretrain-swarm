Hypothesis: Personal 15m 8xH100 baseline for stock 12L data_ref v2 (target_train_wall=790, seconds=900, TTA=false) after job 4 smoke ok (setup 156.2s, 0.438s/step, 44.3 GiB).
Tarball: /workspace/sr53-ink-v2-control15.tar.gz SHA256 aa6fb69157dad2730dbb4937cd861c8e8cda9c6cca43ea2933494d6a8f7b6a19 (all 14 data_ref hashes verified; static/dynamic preflight + smoke ok).
Expected result: ~1225-1315 steps, ~0.222 dev_bpb_tool_args in ~848s total (<900s budget), plus unconfounded S1 step-25 CUDA event snapshot and S1..S3 intervals.
Smoke receipt: job 4 completed ok=True in 239.9s (60 steps, ckpt=0, roundtrip/offsets/causal/stateless=True, dev_access=[]).
Next step: submit scored /workspace/sr53-ink-v2-control15.tar.gz now, then run Rule-10 smoke + scored sr-53/ink-v2-clear15 for paired comparison.
