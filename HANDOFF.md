Staged post-control v2 selective gradient-clear candidate derived only from sr-53/ink-v2-control15@b71186676.
build.py patches only ShardedInklingMuonH.step in optim_zero1.py; archive /workspace/sr53-ink-v2-clear15.tar.gz SHA256 47fdecefc1c85ecca8c82b52588a9dfcc784546d16c2c37f795b33563b7eb93d.
On 8-rank 12L v2 all 4 Muon buckets (28,36,36,36) are padded; synthetic audit counts 643,563,520 logical clear bytes/rank/update potentially avoided (71,565,312 padding-tail kept).
2-rank Gloo parity passed (9L=2945, 12L=3845 exact pairs/rank); dynamic 2-rank CPU preflight 9 pass/1 fail (score dump kwarg), grad_modes 0.0, direct local score checks all true.
Do NOT submit before sr-53's matched scored v2 control15 completes: job 4 (v2 control15 Rule-10 GPU smoke) occupies the slot ahead of scored v2 control15.
