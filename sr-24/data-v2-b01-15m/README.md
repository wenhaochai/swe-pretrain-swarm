# sr-24/data-v2-b01-15m — Bidirectional 1st+2nd-Order RFC-8259 Escape-Conjugate Completion + Special-Stripped `<tool_call>` BPE

1-factor Data+Tokenizer treatment on `/opt/start/data_ref` v2 (`budget.json = {"seconds": 900, "test_time_adaptation": false}`).
All 12 non-`train.py` `.py` files are 100% SHA256-identical to `/opt/start/data_ref` v2; `train.py` modifies ONLY `fit_copy_tokenizer`:
1. Strips `specials` from `tc_spans` identically to `texts` so BPE merges are not wasted on dead substrings of special tokens.
2. Completes missing bidirectional 1st-order (`raw <-> escaped`) and 2nd-order (`escaped_1 -> escaped_2`) RFC-8259 escape conjugates in rank order (`conj_reserve = 512` at `V=32,768`, backfilling unused slots to exact `V=32,768`), lifting `n_bij_pairs: 124 -> 237` (`1.91x`) and `n_sec_escape: 8 -> 83` (`10.38x`) while preserving `n_gutter_trans = 578` (`100%`) and improving `unseen_args_B/tok` (`3.5852 -> 3.5873`).
