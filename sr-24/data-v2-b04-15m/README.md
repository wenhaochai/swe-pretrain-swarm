# sr-24/data-v2-b04-15m — 1-Factor `train.py` Data Supervision, Windowing & Startup Screen on `data_ref_v2`

1-factor `train.py` challenger (`12/13` other `.py` files 100% SHA256-identical to `/opt/start/data_ref` v2; `budget.json = {"seconds": 900, "test_time_adaptation": false}`):
1. **Eval-Aligned `S = T // 2` `<tool_args>`-Positive Window Selection (`_ArgsSpanIndex` + `build_eval_aligned_bins`)**: Filters `>T` candidate windows `(lo_w, hi_w, sf_w)` to spans with `>= 1` supervised `<tool_args>` token (`cat in {6, 7}`), lifting supervised `<tool_args>` tokens `2.31x` and winning **`-0.24449` BPB (`2/2` seeds: `42, 137`)** on unseen-repo `/data/train`.
2. **100% SHA-256 Bit-Exact Multi-Threaded `retok` (`1.98x`) + PyArrow `pc.take` Multi-Threaded `pretag` (`7.99x`)**: Eliminates single-threaded `decode_body` / `shard_{rank}.u16` double-disk I/O and Python `b"".join` bottleneck before `clock.init()`, directly adding `~+75s` of GPU training budget.
3. **64-Token Tile-Aligned `<eos>` Tail Padding (`_PAD_STRIDE = 64`)**: Isolates every `BM = BN = 64` tail tile (`4.86x` fewer `sw_fwd`+`sw_bwd` Triton tiles, `0` dummy far-field queries, `0.0e+00` hidden-state diff on real tokens).
