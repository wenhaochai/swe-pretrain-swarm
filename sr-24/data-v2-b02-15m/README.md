# sr-24/data-v2-b02-15m — Zero-GIL Subprocess `/dev/shm` SPSC Ring + `K=8` Best-Fit Multi-Bin `extra_stream`

1-factor `/data/train/extra` streaming & packing treatment on `/opt/start/data_ref` v2 (`budget.json = {"seconds": 900, "test_time_adaptation": false}`).
All 12 non-`extra_stream.py` `.py` files are 100% SHA256-identical to `/opt/start/data_ref` v2; modifies ONLY `extra_stream.py`:
1. Moves `gzip` + `json.loads` + `CopyTikTok` encoding + `ToolArgsTokenTagger.tag_session_slice` out of in-process `threading.Thread` workers into isolated `subprocess.Popen` OS workers (`torch`-free, unlinked `/dev/shm` `mmap` ring buffer + non-blocking POSIX SPSC `os.pipe` descriptors), eliminating the `2.00x` Python GIL slowdown (`433 ms -> 618 ms/step` across `t_frac 0.25–0.76`).
2. Replaces 1-bin online flushing (`mean elig_frac = 0.7775, min = 0.3054` on `< T` windows) with `K = 8` Best-Fit Open Bins (`mean elig_frac = 0.9310, min = 0.8952`), reducing total `T = 32,768` window waste by `-49.6%` (`12.52% -> 6.31%`) and lifting supervised `<tool_args>` tokens per window by `+8.9%` (`4,161.8 -> 4,533.0`).
3. Shards `auto_discover_subsets` full schedule disjointly across `world * n_workers` (`16` workers across 8 ranks) so every worker samples the exact runtime-discovered subset mixture without skew.
