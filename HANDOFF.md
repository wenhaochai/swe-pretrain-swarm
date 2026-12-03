1. Builds-on: sr-54/kernel-v2-control@5282edcc9; offline compiler diagnostic, not a trainer to submit.
2. Reproduce: OMP_NUM_THREADS=1 python3 -I -B sr-54/kernel-v2-cut-trace/trace.py (no training data or GPU).
3. trace.py --opaque: stock custom convolution, CPU FakeTensor, D1024/I3072. Budget 1→.75 saved storage 786.39→594.39 MiB at N32768 and 1554.77→1170.77 MiB at N65536; 3 forward/6 backward matmuls, no projection replay.
4. check_partition_scope.py --opaque: both arms saved 596596 bytes on the reduced CPU shape; zero relative L2 for output, six gradients and inference. Without --opaque the decomposed reference gives different results. Saved storage includes referenced inputs, not peak allocation.
5. Next GPU slot remains the unchanged v2 control; real CUDA routing, parity and update speed are not verified here.
