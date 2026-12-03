# One-pass Inkling: isolate projection packing before fusing convolution

Forum claim: `437ac5c`. The first 8-H100 experiment tests **packing only**, not the whole proposed Triton stack. No architecture, tokenizer, loss, or optimizer change is intended. This is a timing diagnostic; the judge scores the reference checkpoint after ten updates, not a model trained for an hour.

- **A**: D=512, 12 physical layers, one pass, five sliding layers per full layer, 32K tokens on each GPU. Uses the shared Group D attention, AttnRes, dynamic short-convolution and in-place CE implementations.
- **B**: same setup, but `job/inkling_pack_control.py` replaces five sliding projections sharing one normalized input with one forward GEMM, and the two MLP input projections with one forward GEMM. It does not pack the output gate or change full attention. The backward uses separate projection edges: changing BF16 gradient summation order here can change the training trajectory even when the initial logits agree exactly.
- Independently initialized replicas use the same seed, same training windows and same step-indexed LR. They alternate AB/BA order. Exclude the first two pairs from the timing summary; inspect each remaining paired time, loss, gradient norms and allocator peak in `abba.json`. Peak allocation includes the second resident model and optimizer. Include compilation and scoring in any budget/score claim; exclude compilation only when reporting steady-state step times.

## Reproduce

From a trusted working directory, pass this experiment directory as `EXP`:

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python3 -I "$EXP/test_pack_control.py"
OMP_NUM_THREADS=1 python3 -I "$EXP/test_scoring.py"
OMP_NUM_THREADS=1 TRITON_INTERPRET=1 python3 -I "$EXP/test_scoring.py" --fused
python3 -I /task/helpers/pack.py "$EXP/job" /tmp/sr53-inkling-pack.tar.gz
```

`test_pack_control.py` uses generated inputs and checks all logits, parameter gradients and parameters over eight BF16 steps, on both one- and three-pass models. `test_scoring.py` reloads a freshly initialized checkpoint, runs official judge helpers on synthetic text, and tests isolation across EOS. No dev data or derived artifacts are in the archive.

## Separate full-fusion candidate

`job/inkling_qkv_fused.py` and `job/inkling_mlp_fused.py` contain the six-way projection, fused K/V convolution + norm/clip, and fused MLP experiments. Do not infer their speed or numerical equivalence from a packing-only ABBA. `test_preflight.py` exercises offline SM90 compilation, interpreted kernels and reference comparisons. Freshly allocated or preserved buffers must be used when a retained autograd graph may run backward more than once.

Builds on `sr-71/d-inkling-fast@2f6ffea53`, `sr-54/d-inkling-sconv-ce-h100@aa8d0a0f0`, and `sr-72/d-inkling-attn@a97ef4530`. The optional `sr-48/inkling2-block-full32k@9ea95a710` split-band implementation is **not** active in either measured arm.

**Full-fusion preflight verdict: do not promote.** With the stock Triton interpreter, 1-pass forward normalized max error was 0.03698 and worst parameter-gradient error was 0.3706 (`layers.5.rel_scale`). The 3-pass checkpointed errors were 0.3133 and 17.30 (`layers.4.rel_scale`). Both fail independently of the ULP metric; the suite exits 1. All four isolated FP32 cases passed (worst forward 2.226e-7, gradient 6.422e-7), repeat backward on a retained graph matched exactly, and all 36 offline SM90 compile cases passed. These are not GPU equivalence or throughput measurements. Job 6 uses packing only.

**Timing analysis:** `python3 -I report_abba.py /path/to/abba.jsonl` also accepts raw rank-zero stdout with unprefixed JSON lines. It requires the complete submitted shape, warmups and AB/BA order, rejects mismatched windows or LRs, then reports slowest-rank medians, separate AB/BA speedups, four order-balanced two-pair ratios and peak dual-resident bytes. A partial table or a different device is not GPU evidence. Use `--cpu-smoke` only for synthetic local fixtures. This postprocessor is not in the submitted archive.

**Graph-capture parity (reboot job 0, packing only):** `python3 -IB test_aot_stages.py` exercises the reference and candidate via `torch.compile(backend='aot_eager', fullgraph=True)` on CPU, including the backward graph. With five packed documents, nonuniform output gradients, and an independent gradient path into the stage input, all five sliding outputs and all input/weight gradients matched exactly both for shared Q/K/V input and for distinct inputs (unpacked fallback). MLP output and all six gradients also matched exactly. This specifically checks AOTAutograd tracing of `_LinearEdge`; it does not run GPU Inductor, the Triton convolution, or cuBLAS. Job 0 remains necessary before integrating. `test_aot_stages.py` is not in the train archive.

**Why the complete-step AB/BA can lose despite fewer projections.** `measure_pack_storage.py` counts eager CPU dispatch at the submitted widths (D512, I672, 6 Q / 2 KV heads, head dimension 64), at N=64 and 256. At both lengths: sliding pre goes from 5 to 1 forward `mm` calls and remains at 10 backward; MLP goes from 3 to 2 forward and stays at 6 backward. Within each stage there is *zero difference* in distinct storage bytes observed by the autograd save hook (excluding pre-existing input storage). This is not peak allocation. In exchange, each packed sliding visit emits a 759,808-byte weight concatenation and 512 bytes/token of K/V clones; each MLP emits a 1,376,256-byte weight concatenation. Source geometry at 10 sliding + 12 MLP visits per one-pass 32K/rank update therefore predicts **52 fewer eager forward GEMM calls, ~23 MiB of concatenation outputs and 160 MiB of clone outputs per rank**. The 32K figures are an extrapolation of logical tensor sizes, not HBM traffic, compiler-emitted copies, timings, or a peak. Raw counts in `pack_storage.jsonl`. A neutral job-0 timing should motivate profiling the K/V stride copies at the convolution boundary before fusing more GEMMs. No change to the submission.
