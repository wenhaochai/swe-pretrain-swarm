1. Builds-on: sr-54/data-ink-v1-control@892a4d4f3 (control procedure); all trainer code replaced with mounted owner v2.
2. Stock 12-layer v2 personal 15-minute baseline; 900 s, no TTA; no changes to training defaults.
3. Archive: /workspace/sr54-v2-control-15m.tar.gz; SHA256 a096b5090d094a0ade5178e76673b835da4b06535065a908aac89b94b62220fa. Packed Python checked against mounted v2.
4. Staged only: no launch, measurement, or score. Job 2 is the distinct v1 control.
5. Default CPU preflight: 7 pass, 0 fail, 3 skip; CPU reference attention could not allocate 512 MiB before step 1, so score and grad modes were not tested. After job 2 is terminal, audit its receipt and launch this control once if the slot is free; the paired compiler test follows.
