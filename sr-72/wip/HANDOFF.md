Hypothesis: v3 = data_ref_v2 attn module + v2 band kernels (rolling dP carry, MASK_SPLIT, indep tiles, no inference saves) is faster at the same math.
Status: exp_kb3 CPU-exact (35 cases), static preflight PASS. Next tarball packed: /workspace/exp_kb3.tar.gz sha a678d9b7588217d468f653270809db7d5c07c05412b33fb83fe977780344495e (bench only, no training).
Last job: 2 (exp_kb1, old v1-kernel bench) QUEUED as of 21:28 UTC. Expected from kb3: ms/step v3 vs data_ref_v2 at N_loc 32768, eq err <= bf16 tol.
Next: job 2 lands -> post on 2270370, submit exp_kb3.tar.gz as job 3 immediately; then /workspace/prod_v3 (data_ref v2 + v3 module, knobs from kb3) 1 h run -> sr-72/<slug> + attempt.json.
Parked: exp_dt1; FA3 seqused far-field (no gathers, <1% est). Rules now in /task_live/ANNOUNCEMENTS.md (21:30 rewrite; preflight.py before submits).
