# sr-69 [V2][130m] K5b: pre-head dropout dose 0.03 -> 0.06, seed 1
Change vs /opt/start/mainline/v1_130m (train.py only): --head_drop_max (default 0.06) threaded into compute_aux_schedules in place of the literal 0.03; same anneal shape (flat to t=0.82, linear to 0 at 1.0). Seed-1 arm: args.seed = 1 after parse().
Tarball sha256 d0fc5fdf; mainline preflight 10/10 PASS (with the dump kwarg removed from the score step).
Motivation: K5 (head_drop 0) seed 0 = 0.153103 (+0.00095 vs base s0), so the dropout direction matters; test the opposite dose.
Status: staged; runs after K5 seed 1 (job 8) in sr-69's single slot.
