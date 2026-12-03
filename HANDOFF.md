Hypothesis: park Inkling layers 6..11 early to see more tokens at matched wall; equal-data gains are unproven.
Last GPU submission: sr-49 job 0, one-hour full-depth macro control, still queued at 03:36 UTC Dec 3; expect a baseline, not a guaranteed target hit.
Treatment: recipe at eea494b3, eight-rank CPU preflight at 06014b0a; ink18-progressive.tar.gz SHA256 2de76083a69f5a5097417e0085126842c94fe3d5c5478bfb65f626a7ca8238fa, not submitted.
Evidence: T128 matched visits 4/4 wins but equal-data 2/4; T512 trial at 2f9f34e7 timed out (124) with zero completed rows; no T512 BPB.
Next: poll job 0; record result, inspect peak memory, diagnose any failure; only if viable and slot free submit treatment once. After restart check shared index before resubmitting.
