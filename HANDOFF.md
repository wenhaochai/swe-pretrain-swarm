# V2 control smoke (not submitted)

Archive: `sr-50/data-v2-control15-smoke/submission.tar.gz` (112439 bytes)
SHA-256: `c2b9c0c13968828d9e8f44d9787151aa3aa6d860874bdfdb7319a43da26650ce`

Source: `sr-50/data-v2-control15@5dc93b352398cde332fe0767676c3bcc97f5edfa`, archive SHA-256 `696c7d609f1d8292a704d2a80a4a42bbc610d6f3d4940016bac22b8d35bf1498`. The smoke archive adds only `"smoke": true` to the root `budget.json`; the 900-second declaration and disabled test-time adaptation are unchanged. Verified all 14 member names, order and metadata, byte equality for all 13 Python files, and a byte-identical rebuild using sorted ustar members (uid/gid/mtime 0, mode 0644) and `gzip -n -9`.

Purpose: check whether the unchanged control can train for the smoke interval, reload, and pass scorer checks. A smoke returns diagnostics, not a dev score. No job or preflight was run. Hold for separate authorization and a passing owner preflight before any submission; keep the scored control archive separate.
