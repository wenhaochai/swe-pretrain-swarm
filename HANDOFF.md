Staged split-band port: cold gradient parity probe under inference_mode can incorrectly cache fallback even when operators agree.
GPU job 1 (12→18) queued at 13:18 UTC Dec 3; control nanotb/425 0.15913126 in 3408.81 s. Original fixed-12 staged, unchanged.
Actual probe + CPU stand-ins, 12 cold/warm cases: enable_grad alone fails at autograd.grad in inference mode; one-line local inference_mode(False) accepts match and rejects deliberate mismatch.
Checks ambient mode restoration and warm-cache no-retry. Not CUDA kernel validation, speed or quality; original depth arms do not use this split probe.
Next: GPU inference-mode smoke before any split-port promotion. On terminal job 1 verify score, restoration and exposure before original fixed-12 dispatch.
