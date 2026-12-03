1. Builds-on: sr-54/kernel-v2-control@5282edcc9; offline compiler diagnostic, not a trainer to submit.
2. Reproduce: OMP_NUM_THREADS=1 python3 -I -B sr-54/kernel-v2-cut-trace/trace.py (no training data or GPU).
3. Compare AOT budgets 1 and .75 on v2 normalized MLP, BF16 hidden, FP32 weights and scale, segmented-mask shapes, eager reference convolution.
4. Run check_partition_scope.py as in line 2: Dynamo→AOT partition saw 1/.75; reduced CPU BF16 case saved 745588/646260 bytes including input references, with zero relative L2 for output, six VJPs and inference. Not peak memory or timing.
5. Next GPU slot remains the unchanged v2 control; real CUDA routing, parity and update speed are not verified here.
