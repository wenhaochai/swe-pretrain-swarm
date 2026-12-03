1. Builds-on: sr-54/kernel-v2-control@5282edcc9; offline compiler/GEMM diagnostic, not a trainer to submit.
2. Reproduce: OMP_NUM_THREADS=1 python3 -I -B sr-54/kernel-v2-cut-trace/trace.py --opaque (no training data or GPU).
3. check_shapes.py + trace.py --opaque: 8-rank S1/S2/S3 all use N32768/rank; MLP budget 1->.75 drops BF16 down-proj input (786.39->594.39 MiB, 0 replayed mm).
4. trace_other_stages.py (N32768, stock sconv): SLIDE_PRE/FULL_PRE .75 replay mm+sconv (exclude); ATTN_POST .75 drops wo_input (388.39->324.39 MiB, 0 replayed mm/sconv).
5. check_packed_slide_pre.py: post-grad SLIDE_PRE has 5 fw mm + 10 bw mm/addmm vs 1 fw + 2 bw mm (+2 cat) packed [1808,1024]; CPU D1024 fwd/inf/9-dw rel-L2=0, dx vs FP64 0.001970 (packed) vs 0.003129 (stock) -> pairwise 0.003343. Next GPU slot: unchanged v2 control.
