Hypothesis #8760394 (completed, falsified at 15m): sibling-stratified selection scored dev_bpb_tool_args=0.23266939 (nanotb/540, 1080 steps, 872.65s) vs nanotb/510 (0.22425338, 1224 steps).
Root cause: wall_so_far=212.8s compressed train_budget to 549.2s (-144 steps) + in-process extra GIL stall (450ms->569ms/step).
Active queued job 5: #8d35d18 (/workspace/sr52-data-v2-extra-subproc.tar.gz, sha256 210f8669d80b5c63b78b2d5796f79cd72b8fd3fcfe3b3579d9e5c817b63b0419).
Expected for job 5: ~1325..1410 steps in ~850s and ~0.211..0.217 dev_bpb_tool_args vs nanotb/510 (0.22425338).
Next: stage #393a7cc recovery-turn weighting recipe from 2-seed CRN probe and monitor job 5.
