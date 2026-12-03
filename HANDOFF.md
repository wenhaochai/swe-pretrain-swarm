Concurrent CPU benchmark, eight independent rank processes x two stock reader threads vs one shared producer delivering over pipes: all 384 ordered TRAIN docs matched in each of four passes.
Stock/shared/shared/stock 4.185/7.194/7.508/3.897 s, shared/stock 1.719x and 1.926x. Speed gate failed. Fewer scanned bytes did not improve warm-prefix delivery time; do not promote this design.
No tokenizer, packing, trainer contention or GPU in timing. sr-28 separately claims multiprocessing/shared memory (#c536f8b); share negative result, do not duplicate that branch.
Job 2 (retired v1 reference) queued at 16:57 UTC Dec 3. No second GPU dispatch or v1 treatment. Monitor 17db78da targets v2 control.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
