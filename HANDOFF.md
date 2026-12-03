Saturated startup prefill test, stock two live v2 extra workers on ranks 0/1: T16K->32K queue clear discarded 37 windows/rank (74,844/85,228 valid arg targets), no prior pops.
Direct T32K startup retained all 37/rank; time to full T32K queue 11.21->5.80 / 12.20->6.72 s, process CPU 2.52->1.29 / 2.87->1.50 s. Not trainer wall savings; source cursor differs.
Keep exact v2 control. For startup optimization test deferring producers until T32K switch; compare to direct T32K readiness and worker-prefix content, not just discarded bytes.
Job 2 (retired v1 reference) queued at 17:46 UTC Dec 3; conditional release pending; no concurrent submission. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
