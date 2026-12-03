Hypothesis: replacing a repeated system body with one token changes 32K window count and raw history available at argument starts; either direction of history change is possible.
Last GPU submission: sr-49 job 0, one-hour full-depth macro control, still queued at 04:30 UTC Dec 3; expect a baseline, not a guaranteed target hit.
Preferred unsubmitted treatment: sr-49/ink18-preflight-recovery, ink18-progressive-pffix.tar.gz SHA256 ddafb12c754c2703549b8566e777ef8039c482a74e9fd25433453a22ff4dd5c4; supersedes the old unsubmitted archive.
Verified 128 train sessions: macro vs same-rank bypass reduced 311 to 303 windows and 8,855,595 to 8,522,531 input positions; across 5,735 argument starts history grew/equal/shrank at 259/3443/2033, median zero. No BPB or latency measured.
Next: inspect job 0 result/memory. If successful and slot free, dispatch corrected progressive once. If OOM handler fails, rerun a repaired full-depth control first; never cancel just for this conditional issue.
