Hypothesis: resolved-only primary sampling for the last 30% of wall time (phase2_frac 0.70, res0_rel 0 in phase 2; phase 1 = reference plan) lowers dev tool-arg BPB vs own 15m control.
Code: sr-69/data-res1-cooldown15/ (= /workspace/exp15, packed /workspace/sub15.tar.gz sha 2dcb8e2f); control sr-69/data-ref15-control (sha b25f8c59).
Queue: slot blocked by arch-only job 2 (cancel requested #7df80e8). Order: control first, then this treatment.
Check: CPU 2-rank smoke --max_steps 10 (phase switch at step 7) running, log /tmp/sm15/log.
Builds-on: sr-69/data-ref15-control@f3f9a5247, sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2
