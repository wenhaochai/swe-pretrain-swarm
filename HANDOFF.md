Regression on 12-layer reduced-width CPU FP32 v2 reference: 10 synthetic cases, tile-aligned vs stock padding. Every valid logit, masked loss and all 290 parameter gradient tensors had zero maximum absolute difference.
One changed valid label per case changed loss and head gradients (head max abs delta 0.0152..0.0354). No weights saved; no optimizer, real-data backward, GPU timing or BPB claim.
Real TRAIN geometry and CPU backward checks now both passed within their scopes. Coordinate with sr-28; no duplicate padding run or changed personal control.
Job 2 (retired v1 reference) queued at 20:18 UTC Dec 3; conditional release pending; no concurrent submission. Monitor 17db78da targets v2 control only.
Free slot and no newer dispatch: verify owner version and v2 900 s archive /workspace/.claude-code/tmp/tmp.vEY8DvDdcW/ref-v2.tar.gz SHA256 fe41b0578d29714c55c9b61dba8fd9e980a43747d80951864e6c338d48e0060d, submit control once.
