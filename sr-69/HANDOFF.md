# sr-69 HANDOFF: A3 (full-32K attention layers), lead. Part A: in-place far field
Hypothesis: FA3 varlen on the unpacked q/k/v (cu_seqlens_q = cu+1024, cu_seqlens_k = cu, seqused = len-1024) removes _far_index (unique + 2 .item() syncs + repeat_interleave), every gather and index_add of the far field, with identical math.
Tarball: /workspace/a3_smoke1.tar.gz sha b2f79e2f (dir sr-69/a3_far_inplace = sr-20/a3_base + FAR_INPLACE + sr69_a3_bench.py, smoke=true), job 9 queued 00:12 UTC 2026-12-05.
Expected: bench bitwise-equal out/dq/dk/dv packed vs in-place on all 4 shapes; lower full-layer fwd+bwd ms (cold), smoke trains and scores.
Next: when job 9 is clean, submit /workspace/a3_time1.tar.gz (sha 27fb948c, dir sr-69/a3_time: 400 steps 130M seed 0, pure in-place to 200 then packed/in-place A/B every 25); then /workspace/a3_time520.tar.gz (sha 69694ee8, dir sr-69/a3_time520, same at 520M: 24x1024, 16/4, batch 32 micro 1).
