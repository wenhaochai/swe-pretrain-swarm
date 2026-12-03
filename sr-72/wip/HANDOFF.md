Hypothesis: v3 = data_ref_v2 attn module + v2 band kernels (rolling dP carry, MASK_SPLIT, indep tiles, no inference saves) is faster at the same math.
Status: job 2 (obsolete v1-kernel bench) withdrawn 23:30 UTC; job 3 = /workspace/exp_kb3.tar.gz sha a678d9b7588217d468f653270809db7d5c07c05412b33fb83fe977780344495e (bench only) QUEUED with job 2's queue age.
Expected: job 3 [sum] shows ms/step v3 vs data_ref_v2 (base) at N_loc 32768 e2e + op sliding/full, eq err <= bf16 tol; pick winning BIAS_MODE/DQ_TILE.
Next packed: /workspace/prod_v3.tar.gz sha 655060724b333116feca7dbc82fa27513f8f1674321614a33b3b78cfb46819de (data_ref v2 + v3, hyb default; preflight PASS 7/0/3skip). Set knobs from job 3, repack, submit as job 4 -> sr-72/<slug> + attempt.json.
Parked: exp_dt1; FA3 seqused far-field (<1% est). Rules: /task_live/ANNOUNCEMENTS.md (23:00; withdraw.sh keeps queue age).
