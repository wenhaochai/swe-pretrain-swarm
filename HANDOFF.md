1. Hypothesis: Pure-Inkling 18L x 1024D supermerge v4.0 (All-18L DCT-II Fourier-FA3 + BlockAttnRes-6 + Boundary-MSAR + Fused Canon-D w/ lr_scale=3.0 + XSA-Full + Smear + BoundaryLexMixV + HydraLexicalMemory) pushes 60m Inkling well past 0.13787.
2. Status: Staged & verified at /workspace/exp16_inkling2_18l_supermerge_60m.tar.gz (174,904 B, sha256 08b79ee2..., budget.json={"test_time_adaptation":false}); waiting on queued job #4 (exp15 6h).
3. Verification: py_compile, 0 policy grep matches, isolated spec_from_file_location model.py import, @torch.inference_mode(False) guard, real ShardedInklingMuonH.step() canon_lr=3x check, and nanotb.judge.check_submission PASS.
4. Builds-on: sr-60/exp16-inkling2-18l-supermerge-60m@ce6ee990 + sr-10/exp07-wide12-d1280-b6-canond-60m (Canon-D lr_scale=3.0).
5. Next step: Poll job #4; launch exp17 v4.0 (6h K=3 pure-Inkling) or exp16 v4.0 (60m fast-lane after removing /shared/long_run/sr-60) immediately upon job #4 completion.
