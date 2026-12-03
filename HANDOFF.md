Eight simultaneous CPU rank processes x two real extra producers: all ranks got first T32K window by 1.90s; 28-36 recorded windows per rank by 15.6s nominal deadline, only 2/8 at 36.
Slowest rank reached 36 at 20.90s (rank 3, previously 5.91s alone); >=160.74s hypothetical member budget for full prefill using this observed 0.13 phase gap. Not GPU throughput or Dev BPB.
Keep v2 control unchanged. Distinguish first-request readiness from queue fullness; if studying misses next, model actual ramped row requests/refill instead of requiring 36 at start.
Job 2 (retired v1 reference) queued at 18:02 UTC Dec 3; conditional release pending; no concurrent submission. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
