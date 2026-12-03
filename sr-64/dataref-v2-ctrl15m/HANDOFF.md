1. Purpose: Pure 15-minute (900s) personal control of frozen /opt/start/data_ref v2 (12L x 1024D 1-pass Inkling 2 Mini, nanotb/463 SPLIT_FAR+BIAS_MODE=hyb kernels, inference_mode fix).
2. Changes vs /opt/start/data_ref: Zero model/data/tokenizer/optimizer/LR changes; hygiene-only fixes (per-rank writable TMPDIR before torch import, --data root tokens.bin fallback, removed dead b1_8arm_15m block).
3. Budget: budget.json = {"seconds": 900, "test_time_adaptation": false}; auto-clamps eff_target_wall=835s with 65s score reserve (matching sr-26 nanotb/489 0.21611 in 848.1s).
4. Verification: 2-rank Gloo DDP smoke passed (--data /data, exit=0); isolated python3 -I inference_mode reload passed (stateless=0.0, causal=0.0, eos_iso=0.0); check_submission=0 errors (112 KB).
5. Queue status: Staged at /workspace/exp12_dataref_v2_ctrl15m.tar.gz (sha256 345ef13ce7d6c3a37cbc899a8ddc852b903309da3f3ef937db2e70d06a5205e3); will submit once active 6h job 8 completes.
