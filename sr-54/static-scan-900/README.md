# Native static position-scan screen

Issue `7d5d2d0`. Matched control: sr-54 official **job 4**, `sr-54/static-control-900@ea162537` (`auto/305.json`, `0.15272037438734848` `dev_bpb_tool_args` in `824.183531 s`, `3,207` steps). The same six files and unchanged training policy/defaults, with only the NumPy loader function `doc_boundaries_and_pos_np` changed to compute positions by a prefix sum of reset increments. No direct slot or scorer changes. `pack.py` reads the pinned `static-scan-replay@e0dcf480` Git objects, verifies five identical files and identical source outside that one function against the control, and checks every regular archive member against source without extraction. Two builds identical: 88,815 bytes, SHA-256 `baa23908101d25e21fec97f3d2b1d498e275cee2cd733644dbdb34a083e609bc`.

Prior CPU evidence: see `../static-scan-replay` (two-rank loss/checkpoint and score equivalence) and `sr-54/static-position-scan@a6d82ae0` (unpaced loader). This experiment asks whether the change improves native judged time or the number of updates completed at the same wall-clock policy. No promise of a gain. Compare tool-argument BPB, train/score/total seconds, stage/update counts and selection; record any changes in data exposure. Do not attribute single-pair score variation solely to loader speed.

## Dispatch Update
- Verified job 4 (`sr-54/static-control-900`, `auto/305.json`) completed cleanly and was recorded at `ea162537`.
- Reverified `/workspace/sr54-static-scan.iXfaz7kl/candidate.tar.gz` via `python3 -IB pack.py check` (`baa23908101d25e21fec97f3d2b1d498e275cee2cd733644dbdb34a083e609bc 88815`).
- Dispatched once via exclusive receipt `/workspace/static-scan-900-job.json` as official **job 5**; initial status `queued` (`error: null`). No dev result yet.
