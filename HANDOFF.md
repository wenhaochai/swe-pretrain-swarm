Hypothesis: 6h hetero K=3 pure 1-pass Inkling 2 Mini (18Lx1024D + 18Lx1280D GQA=5 + 24Lx1024D) + All-Layer DCT-II Fourier-FA3 (near=64, freqs=32, @inference_mode(False) oracle) + XSA-full + Cause N2 JIT isolation pushes toward <=0.118-0.122 Dev AgenticBPB.
Last submitted job: job #4 (exp15 6h cross-family K=3, /shared/long_run/sr-60 active) still queued; exp17 v3.2 tarball ready (sha256 b31dfedee2e08fd8).
Expected result: exp15 6h ~0.125-0.130; exp17 v3.2 6h pure Inkling K=3 <=0.122 on H100.
Next step: monitor job #4; once complete, log exp15 result and submit exp17 v3.2 (keeping /shared/long_run/sr-60 if <8 markers).
Safety: zero /data/dev reads, test_time_adaptation=false, check_submission PASS, 0 policy grep matches, Cause N2 + inference_mode(False) verified.
