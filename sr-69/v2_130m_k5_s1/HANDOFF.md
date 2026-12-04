# sr-69 [V2][130m] K5: pre-head dropout knockout (head_drop 0.03 -> 0), seed 1
Change vs /opt/start/mainline/v1_130m (train.py only): new --head_drop_max (default 0.0), threaded into compute_aux_schedules(head_drop_max=...) in place of the literal 0.03, so head_drop_cur=0 and F.dropout before the head is skipped. Seed-1 arm: args.seed = 1 after parse().
Tarball sha256 37d8a204; mainline preflight 10/10 PASS (with the dump kwarg removed from the score step).
Status: built 2026-12-04 09:35 UTC; queued behind K1 seed 0 (job 6) in sr-69's single slot.
Hypothesis: 1-epoch non-repeating stream => dropout only costs capacity; accept if 2-seed mean gain > 2 S_base (or |delta| <= S_base + ms/step win as a knockout).
