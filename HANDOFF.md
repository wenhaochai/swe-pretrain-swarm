Hypothesis: giving session-copy targets without an earlier in-crop bigram the synth CE weight improves held-session argument NLL.
GPU job 1 (12→18) queued 08:25 UTC Dec 3. Fixed-12 candidate at 32a93c9a8 remains unsubmitted. Control job 0: 0.15913126 in 3408.81 s.
CPU only: 72 fit / 24 held TRAIN sessions; same tokenizer, fixed arg-rich T128 crops, six-layer one-pass D64, AdamW, three seeds × 64 updates × 4 windows. Only affected weight .96→1.24 changes.
Freeze: report each paired local-minus-session delta in equal-session and pooled argument nats/token; positive is worse. Consider a longer-context replication only for 3/3 negative equal-session with nonpositive mean pooled delta.
Not official BPB or a reproduction of production weighting/optimization. No GPU dispatch while job 1 pending; no weights or data text shipped.
