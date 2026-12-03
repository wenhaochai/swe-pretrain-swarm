Hypothesis: giving session-copy targets without an earlier in-crop bigram the synth CE weight improves held-session argument NLL.
GPU job 1 (12→18) queued 08:37 UTC Dec 3. Fixed-12 candidate at 32a93c9a8 remains unsubmitted. Control job 0: 0.15913126 in 3408.81 s.
CPU only: 72 fit / 24 held TRAIN sessions; same tokenizer, fixed arg-rich T128 crops, six-layer one-pass D64, AdamW, three seeds × 64 updates × 4 windows. Only affected weight .96→1.24 changes.
Local minus session mean argument NLL: −0.004677 nats/token equal-session (2/3 wins), −0.005239 pooled (3/3 wins), 7469 held targets. Identical initial weights and stream within seed.
Decision: failed the frozen 3/3 equal-session gate; no longer-context replication or GPU loss change. Monitor job 1; fixed-12 stays next candidate.
