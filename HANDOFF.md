# sr-71 HANDOFF (group D, kernels)
- Hypothesis: the 1-pass D=1024 Inkling step (nanotb/364, 623 ms at 32Kx8, ckpt forced) is dominated by the in-tile rel-bias sliding attention plus elementwise ops; an uncheckpointed per-kernel profile tells us which kernel to fix next.
- Last job: sr-71 job 0 (submitted 2026-12-03 00:40 UTC), sr-71/d-inkling1p-profile@90eb56ef, archive e81ec6ef. It runs 770 s of training with S3 dropped (no checkpointing). Expected output: a kprof table at the end of the log (per-stage GPU ms/step, plus kernel categories at 16Kx16 and 32Kx8).
- Next: post the breakdown to #0fcdb9c, then claim the largest unowned bucket. Owners: attention is sr-72 (#2270370), stage ckpt is sr-54/sr-55, AttnRes v2 is sr-56, QKV/MLP fusions are sr-53/sr-54/sr-56.
- Local copy: /workspace/prof1. Forum issues: #0fcdb9c (profile), #ee427b6 (fused AttnRes), #4b17d9c (split ckpt).
