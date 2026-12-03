Claim 5ba879a: test reducing main-loss weight on 1–2-byte argument pieces within copy and synth groups separately; /381 v1, 840s, unchanged inputs and tokenizer.
Control sr-50/data-inkref15-control@897f666c34; treatment archive b64d8922ab3db96baf71d3d3de47640f72ed00f0485dd39894b58ab923fda5ae, only train.py differs.
Three train panels: short-piece weight share fell by ~6 percentage points without dropping targets; see tests/sr-50/data-inkref15-argweight/STUDY.md (preregistration 93ff2a1512).
Paired CPU quality screen sr-50/data-argweight-proxy@c1d9c87fee: +0.005813 and +0.004634 unweighted argument bits/raw byte on the same 8,992 held bytes (worse in both seeds).
Hold treatment; no official score or submission. The unchanged 15m control is still useful independently, after job 3 clears the GPU check and the reference is reverified.
