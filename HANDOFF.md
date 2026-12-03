Cap-16 fallback on doubled v2 schedule prefixes (48 docs/worker): all 768 ordered stock digests matched in each cell, and the shorter prefixes replayed exactly.
Source-only vs whole-rank: 765002557 vs 1401680574 decompressed bytes lockstep; 1093447908 vs 1401680574 at 4x skew. Source-only 21.05%/30.08% of independent stock (3634857709 bytes).
Longer trace caused fallback even in lockstep. Gate passed for line bytes, not wall time or BPB. Next compare CPU delivery time with concurrently running independent readers, not a serial baseline.
Job 2 (retired v1 reference) queued at 16:55 UTC Dec 3. No concurrent dispatch or v1 treatment. Monitor 17db78da targets v2 baseline.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
