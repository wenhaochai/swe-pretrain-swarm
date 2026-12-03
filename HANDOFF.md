Hypothesis #8d35d18: per-rank subprocess ExtraWindowStream + sparse_2048 tail pad removes GIL stalls and cu_seqlens fragmentation.
Last official job 2: obsolete v1 control still queued; stock v2 control (#70839a3) dispatches first once slot clears.
Audit result: subproc_stockpad has 32/32 literal parity, cuts max_loader_next_ms 4/4 (21-29ms->7-11ms, 0 misses), wins 3/4 CPU ABBA pairs (median 0.882x, fails 4/4 gate under host load 35-83).
Critical /463 kernel finding: sparse_2048 cuts cu_seqlens 17222->10 (32/32 active tgt/mask, 23/32 raw tgt) but ADDS +1859 fwd band tiles/layer and +4797 FA3 tokens/full-layer on padded windows.
Next: reject sparse_2048 for v2 GPU kernels; park subproc_stockpad behind official stock v2 (#70839a3), #8760394, and #1a461cb; begin next clean v2 data hypothesis.
