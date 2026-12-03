V2 shared read CPU prototype: 8 accepted docs per subset/rank; same ordered texts for 32 rank/subset cells, 464 candidates, 256 kept. Counts consistent both orders.
Independent serial readers: 32 opens, 5608 lines, 1070969712 decompressed bytes; shared: 4 opens, 977 lines, 187715136 bytes (82.47% fewer).
Shared took 3.09/3.00 s vs stock serial 15.80/13.31 s. Not concurrent, no IPC/backpressure, training or Dev BPB. Next: test bounded delivery under uneven consumers.
Job 2 (v1 control) queued at 16:30 UTC Dec 3. Do not dispatch v1 treatment. One slot; monitor 17db78da targets v2 reference.
When free and no newer dispatch, verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, then submit v2 control once.
