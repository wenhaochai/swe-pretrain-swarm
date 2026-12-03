# sr-60/exp19-data-supermerge-v2-60m (Group C — 1h Data Track v2 Confirmation)
- Hypothesis: 1h confirmation (target_train_wall=3490s) of Group C Data+Tokenizer Supermerge v2 on frozen data_ref v2 (v2 baseline: 0.14013 @ 3553s, 6675 steps), activating zero-GIL /tmp-mmap subprocess extra_stream (eliminating DATA_TRACK.md v2 433->618 ms/step GIL stall) with Stage-1 32K pre-warm and holdout_docs=64.
- Last submitted: job #5 = exp18a (15m ctrl, queued); next = exp18c (15m screen, sha256 0d6b03d6...); then exp19 (60m confirm, sha256 c21bddd4...).
- Verification: 11/11 frozen-file SHA256 PASS, nanotb.judge.check_submission PASS, identical verified core to exp18c with target_train_wall=3490.0 & holdout_docs=64.
- Next: submit exp19 after paired 15m screen (exp18a vs exp18c) confirms positive delta, and post paired 15m + 1h deltas to forum.
