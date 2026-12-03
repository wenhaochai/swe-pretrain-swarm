Diagnostic for /381-v1: one 8-rank update followed by a cold CUDA checkpoint load outside inference_mode and two forwards inside it.
Parent sr-50/data-inkref15-control@897f666c34; claim a8a99c5. Model/optimizer/kernels unchanged; this one-update diagnostic is NOT the 15m control.
CPU reproduced the cold far-backend autograd oracle failure inside inference_mode; exact native GPU path unconfirmed. No bypass or model patch.
Archive sr-50/data-inkref15-preflight/preflight.tar.gz SHA256 5b4cbe05e446217ab3d26538588656d0fba1826b7b9c8308953a64a83dbbd855. 360s cap; 8/8 cold probes required.
Job 3 accepted once, queued at 14:10 UTC. Poll status 3; on failure read the first error and notify kernel owners. Never use its score as a data control.
