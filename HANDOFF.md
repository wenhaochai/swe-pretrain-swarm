Claim 5ba879a: test reducing main-loss weight on 1–2-byte argument pieces within copy and synth groups separately; /381 v1, 840s, unchanged inputs and tokenizer.
Control sr-50/data-inkref15-control@897f666c34; treatment archive b64d8922ab3db96baf71d3d3de47640f72ed00f0485dd39894b58ab923fda5ae, only train.py differs.
Three train panels: short-piece loss-weight share fell by ~6 percentage points; no dropped targets, worst relative mass discrepancy 8.43e-8. No quality result.
Full protocol, per-panel results and replay instructions: tests/sr-50/data-inkref15-argweight/STUDY.md; preregistration 93ff2a1512.
No treatment submission. Await job 3 GPU diagnostic, then matched 15m control before treatment; re-pin both arms if owner switches versions.
