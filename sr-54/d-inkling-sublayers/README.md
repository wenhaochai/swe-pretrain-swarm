# Dense sublayers for Inkling 2 Mini (#1162ff4)

**Research branch, not a deployable four-stage patch.** No H100 step-time, peak-memory or dev result is available for this experiment.

## Forward-only packing control

`inkling_packed_mlp_control.py` is independently usable. It replaces the two forward gate/up GEMMs with one wider GEMM. Backward still computes separate bf16 input gradients, then adds them. It leaves softcap, RMSNorm, ShortConv, parameters and the optimizer alone. `patch(M)` should be applied before `M.compile_blocks()`.

`test_packed_control.py`: **6/6 synthetic updates bitwise identical** to the stock CPU model at both `loop_num_passes=1` and `3`: 0/159 state tensors different at every update, zero loss difference. Commands below use six layers at D=64, not production dimensions. BF16 GEMM algorithms can change with matrix shape or backend; do not infer GPU equivalence from this test.

`test_packed_widths.py`: the CPU eager output and all six activation/parameter gradients were bitwise identical at `N=35` for both `(D,I)=(512,672)` and `(1024,3072)`. `bench_packed_stage.py` is a separate, not-yet-run 8-rank stage benchmark: it requires exact parity on every rank before measuring ABBA and does not measure trainer step time.

## Four-stage candidate

The broader implementation targets both attention pre-stages, attention post, and MLP post. In the initial six-update CPU screen both all-disabled controls matched exactly, but every enabled configuration (six per loop count) diverged at the first update. Peak relative loss differences for all stages were 0.386% (1 pass) and 3.89% (3 passes). This blocks adoption. With identical per-projection adjoints at N=35, one packed backward GEMM differed from stock in 8,806/17,920 shared sliding input-gradient elements. Summing individual bf16 GEMM results in the reference order reproduced that isolated gradient bitwise. Corrections to individual stages do not establish whole-model parity.

After restoring separate bf16 input products, all three N=35 attention-pre eager input gradients matched stock bitwise. The separate RNE-emulation run reproduced all six forward cases exactly; worst absolute gradient error was `1.91e-6`, not zero. Raw Triton interpretation still failed 82 tensor checks (worst relative L2 `0.0421` for the full-attention dynamic K projection's weight gradient). The corrected six-update CPU run exited 1: both disabled controls matched exactly; all 12 enabled configurations diverged on update 1. With all four stages on, the maximum relative loss differences were **0.645% (1 pass)** and **1.59% (3 passes)**; peak parameter differences were `0.0265` and `0.0326`. Recomputation did not change these results. Attention-post alone had identical losses in 1-pass despite six nonidentical state tensors; testing losses alone would have missed that failure. For MLP/attention post, repeated VJPs on retained single-token graphs now agree bitwise with fresh traversals. All 12 RNE-emulated post-stage cases passed the isolated tolerances, but their gradients were not bitwise exact (worst relative L2 `3.07e-4`).

`test_composition.py` checked six installer orders with sr-71's checkpoint and attention-residual modules, sr-56's message gate, and the stock `compile_blocks(backend='eager')`. All preserved the selected hooks. This checks dispatch, not numerical equivalence or Inductor execution.

## Reproduction

Run with one CPU per process (`taskset` to an available CPU) and `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. All inputs are synthetic; no train/dev text is needed.

```
python3 -IB test_train_equiv.py
python3 -IB test_packed_control.py
python3 -IB offline_compile.py
TRITON_INTERPRET=1 python3 -IB test_pre_equiv.py
TRITON_INTERPRET=1 python3 -IB test_post_equiv.py
python3 -IB test_composition.py --stack-dir /path/to/sr-54/d-inkling-sconv-ce-h100/job --msg /path/to/inkling_msg_gate.py
```

The installed Triton interpreter truncates the default fp32→bf16 cast, unlike PyTorch's round-to-nearest-even. `diagnose_interpreter_rne.py TEST.py` runs a **separate emulation diagnostic**, not a native interpreter or H100 pass. The native failure must be reported independently. Offline SM90 compilation passed all 48 configuration checks: zero stack, local and spill bytes, maximum 254 registers/thread and 1,024 bytes of shared memory/block. The `HD=64` dynamic K/V convolution backward went from 176 bytes of stack at four warps to zero at eight (252 registers/thread). These are assembler results, not a device correctness or speed test.
