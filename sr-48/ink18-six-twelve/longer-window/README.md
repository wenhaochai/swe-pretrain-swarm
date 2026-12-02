# 512-token transfer: 6+12 vs 9+9

Register before readout: retain the 707/808 confirmation split, fresh tokenizer fitting, D96 and 64 matched MuonH updates, local window/lag extent 32, but use T512 in training and scoring. This doubles nominal tokens/update versus T256; absolute BPB across the two training runs is not a context-only comparison. Primary endpoint is the full-PEMA candidate-minus-9+9 BPB at 512. Require both deltas <0 and mean ≤−0.005 to prioritize 6+12 for the next 60-minute GPU run. Otherwise leave 9+9 first. Report live, timing, and same-weight 256-token crop with unchanged targets; no choosing the endpoint afterward. Verify tokenizers, split and call hashes against the T256 records. This is the same panel as independent confirmation, not a third independent replication.

Use `python -I prepare.py ../confirmation /path/to/new-runner` then `PAIR_BASE=... sh /path/to/new-runner/run.sh`.
