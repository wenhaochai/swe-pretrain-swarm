V2 gather tagger, fresh rank 2/3 TRAIN producer prefixes: both workers x 16 T32K windows/rank, alternating pair order; IDs, categories, eligibility and counts identical across arms.
Gather lower in 4/4 pairs. Summed serial producer wall 5.554 -> 4.868 s (-12.34%); calling-thread CPU 2.582 -> 2.412 s. Prior rank-zero mixed result stands; no H100 step-time or BPB evidence.
Keep exact v2 control unchanged. Next useful test simultaneous workers with fixed per-worker quotas and per-worker output parity, not merged queue-order equality.
Job 2 (retired v1 reference) queued at 17:14 UTC Dec 3. Request owner release only if still unstarted; no assumed cancellation, no concurrent dispatch. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
