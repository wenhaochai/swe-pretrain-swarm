Hypothesis: per-channel attention/FFN gains initialized at 2.0/0.5 improve the one-pass 12-layer Inkling parent without a matrix multiplication.
Last sr-50 submission: separate 24-layer job 0, verified queued at 05:26 UTC; this 12-layer candidate has no launch receipt.
Expected comparison: lower ranked dev_bpb_tool_args than nanotb/364 (0.14900468, 3495.39 s, 4578 steps); score not yet measured.
Next: check judge status, launch receipt and leaderboard, then submit archive 275d6ef0a29bba628771c6afb8579a6884db07a214e67d1e39d9a3b5ce8b0af7 once the slot is free.
Transfer study: 4/4 CPU wins, mean -0.024075 BPB. See proxy12_results.json and issue 00cb6c0; compare only official dev score to nanotb/364.
