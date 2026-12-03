1. Builds-on: sr-54/kernel-v2-control@5282edcc9; offline compiler diagnostic, not a trainer to submit.
2. Reproduce: OMP_NUM_THREADS=1 python3 -I -B sr-54/kernel-v2-cut-trace/trace.py (no training data or GPU).
3. Compare AOT budgets 1 and .75 on v2 normalized MLP, BF16 hidden, FP32 weights and scale, segmented-mask shapes, eager reference convolution.
4. See trace.txt for deduplicated saved storage (includes referenced inputs) and projection replay; not peak memory or timing.
5. Next GPU slot remains the unchanged v2 control; real CUDA routing, parity and update speed are not verified here.
