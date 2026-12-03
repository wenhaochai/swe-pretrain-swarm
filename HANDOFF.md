V2 shared reader + independent slow-rank fallback: caps 1/4, rank zero paused. All other 224 docs were verified before releasing it; all 256 ordered stock digests matched in both runs.
Rank zero replayed its remaining 31/28 docs independently after the sent prefix. Shared scan 187715136 + fallback 128056318 = 315771454 decompressed bytes, 70.52% below independent stock.
CPU proof for fixed prefixes/artificial stall only; no throughput or BPB claim. Next test realistic rank/worker source ordering and slower-but-live consumers before any production proposal.
Job 2 (retired v1 control) queued at 16:34 UTC Dec 3. No concurrent dispatch or v1 treatment. Monitor 17db78da targets exact v2 reference.
Free slot and no newer job: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
