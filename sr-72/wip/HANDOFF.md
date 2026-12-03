Hypothesis: v3 = data_ref_v2 attn module + v2 band kernels (rolling dP carry, MASK_SPLIT, indep tiles, no inference saves) is faster at the same math.
Status: exp_kb3 CPU-exact (35 cases); v3 status posted on issue 2270370 (~17:35 UTC). /workspace/prod_v3 = data_ref v2 copy with v3 as inkling_attn_fused.py (unsubmitted, knobs TBD).
Last job: 2 (exp_kb1, old v1 kernels bench), still QUEUED as of ~17:35 UTC; poll loop running.
Next: job 2 lands -> post numbers on 2270370, tune exp_kb3/train.py JOBS, pack+submit exp_kb3 as job 3; then prod_v3 run with winning knobs -> sr-72/<slug> + attempt.json.
Parked: exp_dt1; FA3 seqused far-field (no gathers, <1% est).
