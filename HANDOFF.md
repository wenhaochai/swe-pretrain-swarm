Reversed capacity order on repeated 8-rank live CPU trace; cap12 and cap40 served 239/239 requests each. Process CPU measured at switch, first request per rank, and shutdown.
Cap40 minus cap12: +7.918 CPU-s before length switch, +8.556 from switch to first request, +0.300 from first request through shutdown. 98.2% of difference was pre-request.
Cap12 is primarily a prefill-work reduction on this trace, not evidence it fixes active-stream GPU step time. Staged only; no treatment before unchanged personal v2 score.
Job 2 (retired v1 reference) queued at 19:23 UTC Dec 3; conditional release pending; no concurrent submission. Monitor 17db78da targets v2 control only.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
