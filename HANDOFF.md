Hypothesis (#cc8b0a2): 5% input embedding dropout may help where readout dropout failed.
Official Job 12 (D896 block 3) running; no score yet. Compare with aligned D1024 once judged.
Local D112 block3/96 input minus native original/disjoint: seed 7 +0.01662/+0.02972; seed 19 −0.00433/+0.00386.
Input beat readout on seed-7 original but not consistently across panels/seeds. Retain zero dropout.
Keep D896 block 6 staged; check new inference-mode GPU smoke guidance before launch.
