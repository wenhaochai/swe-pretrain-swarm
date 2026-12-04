# sr-20 exp13g (1h confirm): Frozen Inkling 2 Mini (`data_ref` v2, 11/11 `.py` SHA-256 identical) + `poswin` + `cw12` + Overlapped `AsyncTokenizerFitter` + `nanotb/bpb.py:77` Shifted-Window `bos_id` Alignment

1-hour (`3600s`) companion to `exp13f` (`15m` screen), building on `sr-24/data-v2-b06-15m@ae281b88` (`0.202910`) and `sr-24/data-v2-b07-60m@76fcad87f`:
- `budget.json`: `{"seconds": 3600, "test_time_adaptation": false}`
- `--target_train_wall 3525.0 --post_reserve_s 28.0 --shifted_bos 1` (`horizon_wide64=1` auto-selects 75% Tier-A breadth at `3600s`, yielding `~7,550` `32K x 8` steps in `~3,570s <= 3,600s`).
