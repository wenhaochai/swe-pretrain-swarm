Tested staged cap12 setting with actual live T16K startup -> T32K reset across 8 CPU ranks, not deferred producers. Matched 239 requests all served, min pre-request queue depth 7.
380 windows accounted: 72 T16K cleared (9/rank), zero stale pops/evictions, 239 T32K delivered, 69 remained. Delivered 963047 valid arg targets vs 1000352 with deferred startup; not likelihood or GPU speed.
Candidate remains staged only; require a valid unchanged personal v2 baseline before deciding a capacity comparison. Do not equate produced minus popped with final depth in the stock startup path.
Job 2 (retired v1 reference) queued at 18:48 UTC Dec 3; conditional release pending; no concurrent submission. Monitor 17db78da targets v2 control only.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
