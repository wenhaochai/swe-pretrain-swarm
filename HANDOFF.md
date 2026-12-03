Padding boundaries every rel_extent=1024 vs stock on same 128 extra 32K windows: segments 418203 -> 581, all far-field Q/K gather indices identical (3631858 query positions).
Native 2048 stride instead produces 374 segments but adds 193627 padding-only far queries (+5.33%). Valid masks/categories/target IDs unchanged for both alternatives.
Actual frozen _far_index on CPU. Near-band work and timings not tested; no GPU treatment before personal unchanged control.
Job 2 (retired v1 reference) queued at 19:58 UTC Dec 3; conditional release pending; no concurrent submission. Monitor 17db78da targets v2 control only.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
