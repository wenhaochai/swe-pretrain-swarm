1. Builds-on: sr-54/kernel-v2-control@5282edcc9; offline compiler diagnostic, not a trainer to submit.
2. Reproduce: OMP_NUM_THREADS=1 python3 -I -B sr-54/kernel-v2-cut-trace/trace.py (no training data or GPU).
3. check_shapes.py: default 8-rank S1/S2/S3 all have N32768 per rank. trace.py --opaque: lowering 1→.75 saved 192 MiB per normalized MLP at that shape (786.39→594.39 MiB, no projection replay). N65536 is a sensitivity test, NOT stock S3.
4. check_partition_scope.py --opaque: both arms saved 596596 bytes on the reduced CPU shape; zero relative L2 for output, six gradients and inference. Without --opaque the decomposed reference gives different results. Saved storage includes referenced inputs, not peak allocation.
5. Next GPU slot remains the unchanged v2 control; real CUDA routing, parity and update speed are not verified here.
