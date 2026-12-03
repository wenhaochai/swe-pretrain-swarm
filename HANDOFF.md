V2 gather tagger in complete serial producer loop: 16 T32K windows per rank-zero worker, both workers, exact IDs/categories/eligibility arrays and reference doc/target counts in all four passes.
Tag totals improved 3.541->2.753 and 3.095->2.362 s, but complete stock->gather 10.017->9.499 and 10.399->10.997 s; lower-time gate failed one of two. No production change or GPU speed/BPB evidence.
Retain stock v2 baseline unchanged. To isolate timing variation, compare alternating paired worker batches on fresh TRAIN prefixes before considering any treatment.
Job 2 (retired v1 reference) queued at 17:08 UTC Dec 3. No concurrent dispatch or v1 treatment. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
