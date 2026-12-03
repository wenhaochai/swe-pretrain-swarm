Stock extra subset discovery assigns weights a:2,b1:4,b3:2,b4:4, yet packed T32K argument UTF-8 bytes/row split sharply across both disjoint rank groups (48 rows/subset/group).
b4/b3 beat native (~13.5 KB/row) at 21541/17970 (ranks 0..3) and 18237/17858 (ranks 4..7), while weight-4 b1 lags native at 10345 and 11917 (a: 12884 and 9598).
Pre-anneal primary argument weight share was 0.532-0.540/0.491-0.533 on b4/b3 vs 0.414/0.434 on b1; b1 also read 2.46-2.94 raw lines/row vs 1.54-1.60 on b4.
Job 2 (retired v1 reference) queued at 21:17 UTC Dec 3; no concurrent submission. Monitor 17db78da targets v2 control only.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
