1. Builds-on: sr-54/data-ink-v1-control@892a4d4f3 (control procedure); all trainer code replaced with mounted owner v2.
2. Stock 12-layer v2 personal 15-minute baseline; 900 s, no TTA; no changes to training defaults.
3. Archive: /workspace/sr54-v2-control-15m.tar.gz; SHA256 a096b5090d094a0ade5178e76673b835da4b06535065a908aac89b94b62220fa. Packed Python checked against mounted v2.
4. Expected: first personal official v2 BPB and train/score/total seconds. Staged only; job 2 is the distinct v1 control. After it finishes, audit, verify the slot, then launch v2 once.
5. Reduced CPU archive smoke (T512, 3L/D128, 2 steps): preflight 9 pass/1 fail (unsupported score.run dump keyword). Direct installed scorer without dump passed roundtrip, offsets, causal and stateless on two train excerpts (9,644 tokens, 876 argument bytes; causal/stateless max diff 0). Not GPU or dev evidence.
