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

## Saved-state derivative test

`saved_state_vjp.py` feeds identical FP32 tanh/sigmoid states and upstream gradients into three Triton backward variants. PyTorch narrows the FP32 outputs to bf16 afterward, so neither the forward transcendental approximations nor the interpreter's bf16 conversion can explain differences here. On seed 54 (200,736 triples) the separate-multiply/subtract arm and the explicit `tl.fma(-y,y,1)` arm each differed from stock in 24 gate and 2 up gradients. The installed interpreter evaluates `create_fma` with a NumPy multiply followed by an add. A diagnostic that evaluated just `1-y*y` in FP64 before rounding to FP32 had **zero unequal bf16 gradients**. This is not a proposal to train in FP64.

With implicit contraction disabled, `check_saved_sm90.py` produced both SM90 cubins offline: zero FP32 FMA instructions in the separate arm's PTX and eight `fma.rn.f32` instructions in the explicit arm's PTX (unrolled tile). The interpreter result is therefore not a device verdict. Neither compiled arm was run on H100; the probe does not exercise the full activation forward or the trainer. For a device check, run `saved_state_vjp.py --device cuda` without `TRITON_INTERPRET`; inspect **each arm's** mismatch counts, not just the process status.

```
taskset -c 2 env TRITON_INTERPRET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB saved_state_vjp.py
taskset -c 3 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB check_saved_sm90.py
```

## Activation-only recomputation in the trainer

`recompute_act.py` keeps the two original bf16 GEMM outputs, then recomputes tanh and sigmoid in backward. It does not pack projections or replace RMSNorm, down projection, or ShortConv. The two experimental arms have the same forward and save the same tensors; only their backward arithmetic differs.

With six **synthetic CPU eager MuonH updates** per arm, `ordered` matched stock loss and all 159 state tensors after every update in both 1-pass and 3-pass. `factored` matched the first 1-pass update but changed 133 tensors at update 2; in 3-pass it changed 132 tensors on the first update. Its largest absolute loss differences were 0.01160 and 0.13978, respectively. This is a counterexample to certifying this particular backward from a single successful update.

At N=35, I=672, the unique storages saved for backward **inside the eager activation only** totaled 564,480 bytes (six storages, 24 bytes/element) for stock, versus 94,080 bytes (two, 4 bytes/element) for recomputation. This does not measure process peak, compiled memory, GPU memory, or speed. Recomputation adds work; no throughput benefit is established. No change made to either official trainer.

```
taskset -c 2 env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -IB test_act_trajectory.py --json /tmp/trajectory-new.json
```

## How much of the memory saving survives graph capture?

`test_mlp_storage.py` wraps the **entire MLP stage**, including RMSNorm, all three projections and static ShortConv. It counts unique storages saved across the forward/backward boundary and reports a second total excluding aliases of arguments and the returned output. All four arms (stock and ordered, each in eager and `aot_eager` fullgraph mode) matched the stock eager output and all six gradients exactly at N=35 and 257 and (D,I)=(512,672) and (1024,3072).

**The additional saving from ordered recomputation was 20 bytes per activation element in eager and only 2 bytes per element after AOTAutograd capture**, at all four shapes. Example: at N=257,D=1024,I=3072 the stock-minus-ordered difference was 15,790,080 bytes eager and 1,579,008 bytes under AOT. The stock graph itself retains less after capture; using the eager result to estimate the compiled benefit would overstate it by tenfold in this test. This measures saved storage, not live peak allocation, H100 HBM or step time. Do not prioritize a standalone GPU run on the basis of the eager estimate. Keep the packed-MLP experiment unchanged; measure actual hardware memory and time if this change is considered on an existing device run.

```
taskset -c 2 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB test_mlp_storage.py --tokens 35
taskset -c 3 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB test_mlp_storage.py --tokens 257
```
