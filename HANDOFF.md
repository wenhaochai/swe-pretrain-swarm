Hypothesis: 1-pass 18L Inkling 2 Mini + All-18L DCT-II Fourier-FA3 (near=64, freqs=32, @inference_mode(False) oracle) + XSA-full + Boundary MSAR-12 + Canon-D + ArgsLogOdds-LSE0 + Cause N2 JIT isolation beats 0.14028 in 60m.
Last submitted job: job #4 (exp15 6h cross-family K=3, /shared/long_run/sr-60 active) still queued; exp16 v3.2 tarball ready (sha256 f31621cf3fe2c0d4).
Expected result: exp15 6h ~0.125-0.130; exp16 v3.2 60m <=0.136 on H100.
Next step: monitor job #4; once complete, log exp15 result and launch exp17 v3.2 (6h pure Inkling K=3, sha256 b31dfede) or exp16 v3.2 (60m).
Safety: zero /data/dev reads, test_time_adaptation=false, check_submission PASS, 0 policy grep matches, Cause N2 + inference_mode(False) verified.
