Reference v1 /381: same job 3 archive except the optimizer gradient-clear policy; 900 s, TTA false.
Only overwrite present rows, clear missing rows and the padding tail; independent archive diff verified two changed lines.
Two Gloo ranks, four reduced Inkling updates: 2945 finite exact tensor pairs/rank including inference-mode logits; not a GPU measurement.
Candidate SHA 65f0b8cfdc60e4447bb61c1482101142f33dc1d596563bd58dd1544f689ffe00, not submitted; job 3 occupies slot.
HOLD: mounted v2 is 12 layers, not /381. Preserve job 3 as v1; do not launch this archive on slot release or compare it to v2. Establish a matched v2 control first.
