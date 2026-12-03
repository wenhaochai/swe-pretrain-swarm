Two concurrent v2 extra producers shared tokenizer/tagger, separate 16-window T32K quotas; every per-worker ID/category/eligibility array and historical count matched on ranks 2/3.
Gather lower in 3/4 adjacent pairs but total only 2.9041 -> 2.8914 s (-0.44%). Gate narrowly passed; not compelling compared to pair variation or evidence of improved trainer step time/BPB.
Keep exact v2 control unchanged. No gather GPU treatment on this evidence; prioritize a data-side effect larger than this timing margin.
Job 2 (retired v1 reference) queued at 17:15 UTC Dec 3. Earlier request for owner release only if unstarted is pending; no concurrent submission. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
