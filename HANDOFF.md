V2 TRAIN stream CPU profile: first 16 rank-zero T32K windows per worker, repeated in reverse order. Token IDs/categories/eligibility arrays exactly replayed and prior counts matched.
Across four serial passes: accepted-document retrieval 51.69% of producer wall time, BPE encoding 16.23%, category tagging 31.94%, other 0.13%. Retrieval includes gzip, skips, filters and parsing; not GPU step timing.
No production change. Next data-side test: split retrieval timing between line decompression/iteration and post-read filtering/JSON before optimizing the dominant stage.
Job 2 (retired v1 control) still queued at 16:27 UTC Dec 3; never dispatch v1 native-heavy. One GPU slot occupied; monitor 17db78da targets v2 control next.
Free slot: verify current owner version and no newer job, submit exact own v2 900 s baseline once: /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d.
