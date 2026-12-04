Hypothesis: v3 attn (tile bias grad, dq 32x32 rolling carry, MASK_SPLIT=0) = data_ref_v2 math, faster. Job 3 CONFIRMED: e2e fwd+bwd 1.18-1.21x (394->334 ms mixed), eq at bf16 tol (results in /workspace/job3_status.json, posted on 2270370).
Status: job 4 = GPU smoke of /workspace/prod_v3_smoke.tar.gz sha 312d07cef96011ba05d1f3220093f1e88b5f9fc419c0000cabe682f0ff77ef12 (prod_v3 + "smoke": true).
Next packed: /workspace/prod_v3.tar.gz sha b39dd68dc9e214d0cd8925b468ce3ff45d3d7f2b5db0fe19212e52154e11e463 = data_ref v2 + v3 module + model.py BIAS_MODE "tile" (static preflight PASS). Expected ~370 ms/step vs 433, Dev < 0.1401 at 1 h. Submit right after smoke ok -> branch sr-72/v3-attn-1h + attempt.json.
Running: CPU interpreter test_v3 (prod defaults = knob [5]); if it FAILS withdraw/hold the 1 h job.
Parked: exp_dt1; FA3 seqused far-field (<1% est); fwd kernel tuning (fwd ~58 ms/step now the largest attn family with dkv).
