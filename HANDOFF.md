V2 overflow: detach only the affected source/rank at the same aggregate per-rank cap. All four whole-rank controls reproduced; all four source-only cases matched 384 ordered stock TRAIN documents.
Cap 4, lockstep / 4x skew: 1459.42/1481.77 MB decompressed vs 1618.47 MB both whole-rank. Still costly. Cap 16: 249.67 MB tie in lockstep; 405.41 vs 447.69 MB under skew.
Gate passed on same finite prefixes only, not measured wall time/BPB. Next: check cap 16 on longer prefixes before proposing changes to production.
Job 2 (retired v1 control) queued at 16:50 UTC Dec 3. No concurrent dispatch or v1 treatment. Monitor 17db78da targets v2 baseline.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
