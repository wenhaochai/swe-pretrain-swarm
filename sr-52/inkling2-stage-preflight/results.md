# Two-rank all-stage preflight (#62b3b77)

The planner returned the three distinct official (local token count, sequence length) pairs: (32768,16384), (32768,32768), (65536,32768). Repeating the last stage produced no additional probe.

Two loopback Gloo ranks exercised the trainer's probe coordinator using CPU forward/backward/SGD updates at reduced shapes. Without injection, both visited (96,48), (96,96), (192,96), verifying 24, 24, 36 checkpoint calls. After injecting an OOM on rank 1 at the second probe, both ranks stopped before the third shape and returned the OOM flag. The injected traceback was expected; the launcher exited 0. Both ranks agreed on the maximum synthetic signal (4 normally, 2 with injection). CPU Torch RNG state matched its pre-probe value in both cases.

This verifies probe ordering, coordination and RNG restoration, not CUDA allocator recovery, the outer fallback retry, actual H100 peak allocation or preflight cost. No change to official macro-only job 1.
