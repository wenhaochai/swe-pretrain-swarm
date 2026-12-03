Shared reader bounded IPC prototype: actual UTF-8 TRAIN text to eight CPU processes via pipes, document credits 1/4. Both runs verified all 256 ordered document digests vs stock.
At intentional rank-zero pause, cap 1 had submitted 1 per rank and 217 other-rank docs remained unsent; cap 4 had submitted 4 each and 196 remained. Reader blocked pending release.
Order and credit bounds pass; a deeper buffer delays, does not eliminate, blocking across ranks. No GPU timing/BPB; test independent fallback before production use.
Job 2 (retired v1 reference) queued at 16:32 UTC Dec 3. No concurrent dispatch or v1 treatment. Monitor 17db78da targets v2 control.
Free slot and no newer job: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
