# Sustained stage-local checkpoint policy

Builds-on: `sr-69/exp08-inkling-noloop-60m@d098e66c` (nanotb/364) and `sr-54/d-inkling-stage-prefix@23af3fcc6` (nanotb/421). Question: does a single, sustained checkpoint policy turn the short diagnostic's step-time gains into more training tokens and lower ranked BPB within one hour? Compare official total, steps, tokens, stage breakdown and ranked BPB to nanotb/364. A single seed is not evidence of a reproducible quality gain.

Restore the parent’s time-mode schedule and 3420 s train-wall target. Probe the short prefix first (0/0/2), use six only when needed, abort if neither fits under the unchanged 62 GiB maximum-rank guard. The full updates use the selected policy throughout; no paired synchronization or compiler-budget patch. Preserve stage prefixes in the final log. No change to model initialization, data, optimizer or scorer vs the tested prefix implementation. No adaptation. Outer budget 3600 s including setup and scoring.

`python3 -IB test_preflight.py` tests the actual policy loop with simulated peak readings, testing threshold, allocation failure and abort; it does not test CUDA. Job 1 remains a separate fixed-prefix compiler comparison. Reassess the next slot after its outcome and forum coordination; this branch has not been submitted.
