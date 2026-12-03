Hypothesis: fixed 12-layer one-pass Inkling can trade depth for more examples under the 3600 s cap, and reduce scoring time.
Last submitted: job 1, progressive 12→18; queued at 08:02 UTC Dec 3. Control job 0: official 0.15913126 tool-argument BPB in 3408.81 s.
Prepared only: fixed 12 at width 1024, loop bounds 3:9, two full-attention layers, other recipe settings unchanged from patched control; not identical initialization to parked 18.
Archive ink12-fixed-macro-60m.tar.gz SHA256 a00bd2d1635d2299f449a7463c07b918805629993f6495adefdcb31a5bce0b4a (12 source/config files); eight-rank CPU smoke passed (2 updates, 206 held TRAIN argument bytes, all four checks).
Next: compare job 1 against control on official BPB and actual token exposure; never queue two arms.
