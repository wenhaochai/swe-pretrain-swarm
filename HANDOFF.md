Hypothesis: Selective padding-tail g_tot_buf clearing in optim_zero1.py skips 643.6 MB/rank/step redundant memset vs v2 control job 5 (0.221347 in 847.47s, 1232 steps).
Tarball: /workspace/sr53-ink-v2-clear15.tar.gz SHA256 47fdecefc1c85ecca8c82b52588a9dfcc784546d16c2c37f795b33563b7eb93d (seconds=900, target_train_wall=790, TTA=false).
Expected result: lower opt ms in S1/S2 CUDA events, >=1232 steps in ~847s, and <=0.22135 dev_bpb_tool_args with exact-same-math parity.
Smoke receipt: job 6 completed ok=True in 286.04s (61 steps in 30.31s vs 60 on control, 44.3 GiB, roundtrip/offsets/causal/stateless=True).
Next step: submit scored /workspace/sr53-ink-v2-clear15.tar.gz now, while pre-packing and preflighting sr-53/ink-v2-lex15 next.
