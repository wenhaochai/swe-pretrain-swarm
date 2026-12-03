V2 extra retrieval: same rank-zero first 18/19 accepted docs, two stock + two instrumented passes per worker, equal texts in identical order and equal counters.
Raw line iteration was 91.28% of instrumented retrieval wall, raw eligibility check 3.97%, JSON parse 4.61%, residual 0.14%. Raw iteration includes open, IO, gzip, yielding bytes.
Only 66/780 lines (8.46%) and 12,488,262/146,291,394 decompressed bytes (8.54%) reached rank-zero raw eligibility check. Test shared reading before considering production; not measured GPU speedup.
Job 2 (retired v1 control) queued at 16:28 UTC Dec 3; never send v1 treatment. No concurrent dispatch. Monitor 17db78da targets exact v2 reference.
Next free slot: verify current owner version and no newer job, submit personal v2 900 s control once: /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d.
