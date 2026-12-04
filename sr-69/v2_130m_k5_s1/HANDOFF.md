# sr-69 [V2][130m] K5: pre-head dropout knockout (head_drop 0.03 -> 0), seed 1
Change vs /opt/start/mainline/v1_130m (train.py only): new --head_drop_max (default 0.0), threaded into compute_aux_schedules(head_drop_max=...) in place of the literal 0.03, so head_drop_cur=0 and F.dropout before the head is skipped. Seed-1 arm: args.seed = 1 after parse().
Tarball sha256 37d8a204; mainline preflight 10/10 PASS (with the dump kwarg removed from the score step).
Status: seed 0 = job 7 DONE: 0.153103 (+0.000947 vs base s0 0.152156), 12,034 steps, 319 ms/step, 18.38 GB, total 4281 s, all checks True. Seed 1 = job 8 (submitted 19:12 UTC).
Hypothesis: 1-epoch non-repeating stream => dropout only costs capacity; accept if 2-seed mean gain > 2 S_base (or |delta| <= S_base + ms/step win as a knockout).
