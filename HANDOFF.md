Hypothesis: park Inkling layers 6..11 early to see more tokens at matched wall; equal-data gains are unproven.
Last GPU submission: sr-49 job 0, one-hour full-depth macro control, still queued at 03:36 UTC Dec 3; expect a baseline, not a guaranteed target hit.
Preferred unsubmitted treatment: sr-49/ink18-preflight-recovery, ink18-progressive-pffix.tar.gz SHA256 ddafb12c754c2703549b8566e777ef8039c482a74e9fd25433453a22ff4dd5c4; supersedes the old unsubmitted archive.
Evidence: T128 matched visits 4/4 wins but equal-data 2/4; T512 trial at 2f9f34e7 timed out (124) with zero completed rows; no T512 BPB.
Next: inspect job 0 result/memory. If successful and slot free, dispatch corrected progressive once. If OOM handler fails, rerun a repaired full-depth control first; never cancel just for this conditional issue.
