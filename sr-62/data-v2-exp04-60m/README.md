# sr-62/data-v2-exp04-60m — Data Track v2 1h Confirmation (`target_train_wall=3490.0s`)

Identical to `sr-62/data-v2-exp04-15m` except `--target_train_wall 3490.0` (1h confirmation budget on frozen 12L `data_ref_v2`).
11/11 non-data `.py` files are SHA256-identical to `/opt/start/data_ref/` (v2). Only `train.py` and `extra_stream.py` are modified.

- **Fast Exact `RD-Camel-SuperBPE-v2`** (`V=32,768`, `s1_frac=0.85`, `min_repo_df=3`, `max_bytes=24`, `s2_mb=14.0`): `-0.29409` `<tool_args>` BPB (`2/2` repo-disjoint seeds vs `exp03`), `+17.15%` `B/tok` (`4.831 -> 5.660`).
- **Rank-Synchronized SplitMix64 `should_use_extra(step_key, slot_j)`**: `0%` 8-rank `KVLO` straggler desync (`10,000/10,000` rank parity).
- **Zero-GIL Subprocess `ExtraWindowStream` + `K=8` Best-Fit Packing + `win_scope_tag=1` + BOS Align + `UST-v2`**.
