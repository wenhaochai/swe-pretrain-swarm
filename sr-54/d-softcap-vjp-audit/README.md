# SoftcappedSwiGLU backward: operation order matters (#1bccef9)

The rejected four-stage branch `sr-54/d-inkling-sublayers@2cc1b429` has an eager CPU fallback for its pointwise activation kernel. This diagnostic isolates that function, with bf16 gate, up and incoming gradient tensors. The reference follows the stock FP32 activation graph, casts the activation back to bf16, and obtains both input gradients from autograd. No GEMMs, optimizer, training data or checkpoint are involved.

Across **401,478 synthetic input triples**, all parent forward outputs matched, but **270 gate gradients and 4 up gradients** differed. Three of four first examples on seed 54 had `g=-1.21875`, near cancellation of the sigmoid and tanh contributions. Changing multiplication by a reciprocal to division alone did not fix the issue. Preserving branch order without reproducing the backward primitives did not fix it either.

| Arm, seed 54 | Unequal activations | Unequal gate gradients | Unequal up gradients |
|---|---:|---:|---:|
| Parent CPU fallback | 0 | 144 | 2 |
| Use division for both caps | 0 | 144 | 2 |
| Preserve branch order, ordinary elementwise derivatives | 0 | 63 | 2 |
| Same, stock tanh backward only | 0 | 40 | 0 |
| Same, stock sigmoid backward only | 0 | 24 | 2 |
| Reconstructed arithmetic below | 0 | 0 | 0 |
| Both stock backward primitives | 0 | 0 | 0 |

The reconstruction first forms each upstream branch gradient, retains the cap multiply and divide around the tanh backward, uses `dy * addcmul(1, y, y, value=-1)` for tanh, uses `(dy * (1-y)) * y` for sigmoid, and adds both gate branches in FP32 before narrowing once. This also had zero unequal outputs/gradients at seed 101 with odd-length random tensors. The experiment compares finite numerical values, not the sign bit of zero. The bounded bf16 grid enumerates gate values but samples up and upstream gradient values; it is not exhaustive over triples.

**Implication:** use this as a reference for a separate device test. These are eager CPU results, not bitwise H100 equivalence or speed. The actual Triton implementation also uses different transcendental approximations; this experiment does not establish their equivalence or explain every failure of the full MLP. Do not deploy the rejected four-stage patch. The queued and staged trainers are unmodified.

Reproduce with an available CPU in place of 2:

```
taskset -c 2 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB audit.py --json /tmp/seed54-new.json
taskset -c 2 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB audit.py --seed 101 --random-count 65539 --json /tmp/seed101-new.json
```

`ablation.json` and `odd_lengths.json` retain per-case element counts, maximum errors and a counterexample for each nonexact comparison. The JSON output path must be new. Exit code 0 means the stock-primitives oracle matched; inspect the per-arm counts to assess other variants.
