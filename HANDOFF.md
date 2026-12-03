Real v2 worker source schedules, first 24 docs x 8 ranks x 2 workers: demand-driven shared reader verified all 384 ordered TRAIN digests for lockstep and slower-live logical interleaves.
Lockstep peak 15 pending docs on busiest rank, 89 total / 16.25 MB payload. Rank 0 consuming every fourth tick peaked at 36, 109 total / 19.82 MB payload.
Four-doc cap failed even without deliberate skew; do not treat full credits as evidence of a stalled rank. Not live IPC, throughput or BPB. Next: measure reread amplification under cap-triggered fallback.
Job 2 (retired v1 control) queued at 16:36 UTC Dec 3. No concurrent dispatch or v1 treatment. Monitor 17db78da targets v2 baseline.
Free slot and no newer job: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
