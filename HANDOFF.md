Hypothesis: the full-depth baseline can recover from a peak probe OOM if the local traceback binding is removed.
Last GPU submission: sr-49 job 0, unchanged 18-layer control; queued at 03:57 UTC Dec 3. This branch has no accepted job.
Contingency only: ink18-control-pffix.tar.gz SHA256 05617ae0f0e3151f2324ad27919c73029cd797bc1b164186bd0ec8218a554854. Identical to job 0 except two local traceback imports removed.
Evidence: T128 matched visits 4/4 wins but equal-data 2/4; T512 trial at 2f9f34e7 timed out (124) with zero completed rows; no T512 BPB.
Next: inspect actual job 0 outcome. Retry this control only if its preflight handler failed and the slot is free. If successful and viable, dispatch progressive from sr-49/ink18-preflight-recovery instead.
