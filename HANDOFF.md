Unsubmitted personal 15-minute kernel control on mounted data_ref v2, 12 layers, single pass, stock optimizer.
Only train.py default target_train_wall (3490 to 790) and budget.json (900s, TTA false) differ; sources pinned by reference_sha256.json.
Archive /workspace/sr53-ink-v2-control15.tar.gz SHA256 aa6fb69157dad2730dbb4937cd861c8e8cda9c6cca43ea2933494d6a8f7b6a19 unchanged. Owner CPU preflight: 9 pass, 1 fail (score.run rejects dump); separate direct score on two train excerpts passed roundtrip, offsets, causality and statelessness, matching clear15 BPB exactly. No judge result.
Job 3 remains the v1 control and occupies the slot. Do not cancel it or submit its held v1 selective-clear successor.
When free, preserve job 3 terminal receipt, verify v2 hashes/owner instructions and launch this v2 baseline once before any v2 selective-clear comparison.
