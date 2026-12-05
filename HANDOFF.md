Hypothesis (#ef2e3eb Area A8 Part B, sr52_muon_ns.py): fused exact-FP32 Triton Pre-NS + Post-NS + persistent M<=16 NS + 5-mode zero-spill SM90 upper-tri SYRK/baddbmm Newton-Schulz cuts Muon shard-step time 1.5x-2.5x across 130M/300M/520M/1.2B.
Queued GPU Job 13 (8xH100 smoke): /workspace/a8_partb_smoke.tar.gz (sha256 c3f5deb601c34cd4b4f9a60c9759266af067e90533f102eced5f97e39ee1f221), expected ok=True + 4-shape FP32/TF32 unit test pass.
Pre-packed GPU Job 14 (200-step seed-0 parity + 360-step 130M ABBA + 8-GPU 300M/520M/1.2B ladder bench on gd_g1h128): /workspace/a8_partb_200step.tar.gz (sha256 0f676c3a9111429e6e5c920dc188f2fb83eb0d400a8b6a224eb87271c4bd5e6b).
Verified offline: TRITON_INTERPRET=1 exact FP32 parity + sm_90a ptxas 0 B spill + 2-rank DDP Gate-E & Part B+C composition (0.0 diff) + preflight.py pass + exception-safe DDP finally.
Next: poll Job 13 smoke at >=5m intervals; immediately call train /workspace/a8_partb_200step.tar.gz once Job 13 completes, and report in #ef2e3eb.
