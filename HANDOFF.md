# HANDOFF — sr-43/v2-exp04-tok-conj-prefix-ramp
- Current hypothesis: Completing 1st+2nd-order RFC-8259 conjugate BPE pairs (n_bij_pairs 128->281, n_sec_escape 11->86) + zero-extra-H2D uint8 smooth continuation prefix ramp [128,4096) + no-op Stage 2->3 removal beats v2_exp03 on AgenticBPB.
- Last submitted job & expected result: Job 9 still queued; v2_exp00_ref15m submits first as paired 15m control.
- Key verification: 8-rank Gloo DDP completed cleanly (stop=9.5ms, zero fork), importlib + torch.inference_mode() roundtrip=OK, stateless=0.00e+00, causal=0.00e+00, 11/11 trunk files SHA256-identical.
- Next step: Screen v2_exp00_ref15m -> v2_exp03 -> v2_exp04 at 15m, then confirm winners at 1h.
