Two-bin packing, T32K only, first 96 emitted windows x 4 workers without flush: valid argument targets 1,566,290 -> 1,637,234 (+4.53%, 4/4 improved). All earlier 64-doc summaries reproduced.
At equal window quota, input docs 419 -> 441 (+5.25%); at 640 fixed input docs, emitted windows 587 -> 560. No claim of better delivered args/second or Dev BPB; missed 5% promotion threshold.
No packing GPU treatment. Stock v2 stage1_end=0.12 precedes extra_start_frac=0.25; investigate cost of the initial T16K prefill discarded on length switch, not altered training weights.
Job 2 (retired v1 reference) queued at 17:41 UTC Dec 3; conditional owner release request pending, no second dispatch. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
