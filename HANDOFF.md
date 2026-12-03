1. Builds-on: sr-54/kernel-v2-control@5282edcc9; offline compiler diagnostic, not a trainer to submit.
2. Reproduce: OMP_NUM_THREADS=1 python3 -I -B sr-54/kernel-v2-cut-trace/trace.py (no training data or GPU).
3. check_shapes.py: default 8-rank S1/S2/S3 all have N32768 per rank. trace.py --opaque: lowering 1→.75 saved 192 MiB per normalized MLP at that shape (786.39→594.39 MiB, no projection replay). N65536 is a sensitivity test, NOT stock S3.
4. check_partition_scope.py --opaque: both arms saved 596596 bytes on the reduced CPU shape; zero relative L2 for output, six gradients and inference. Without --opaque the decomposed reference gives different results. Saved storage includes referenced inputs, not peak allocation.
5. trace_other_stages.py (N32768, stock sconv): SLIDE_PRE .75 replays 1 mm + 2 static_sconv; FULL_PRE .75 replays 2 mm + 2 dyn_sconv (exclude both); ATTN_POST .75 drops wo_input (388.39→324.39 MiB, 0 replayed mm/sconv). Next GPU slot remains unchanged v2 control.
