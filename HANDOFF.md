Hypothesis #393a7cc: 1.50x->1.00x cooldown-annealed loss weight on post-error recovery <tool_args> (cats 9/10, +0.248 BPB harder on unseen repos) improves Dev AgenticBPB and heldout_rec_bpb vs nanotb/510 (0.22425338).
Last completed job 6 (#1a461cb warmup-port): CONFIRMED WIN dev_bpb_tool_args=0.21868421 (-0.005569 vs nanotb/510, -0.00184 per-step log-curve residual), 1252 steps, 848.89s.
Active queued job 7: /workspace/sr52-data-v2-recovery-weight.tar.gz sha256 2f8e41d14e52e2cc3b49a253adf9378de75703db096e4d05242289cfb1cc12f6 (116,597 B, 11/11 frozen .py SHA-identical, preflight+E2E PASS).
Expected for job 7: <0.220 dev_bpb_tool_args + lower heldout_rec_bpb vs heldout_nonrec_bpb gap at ~1250 steps (~850s).
Next: run 2-seed CRN ablation on #865dc39 Variant 2 (cut res==0 at last passing tool turn) and pre-pack job 8 frontier Data Track v2 15m + 1h stack.
