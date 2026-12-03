Hypothesis #8d35d18: per-rank subprocess ExtraWindowStream eliminates GIL contention; check sparse_2048 vs stock_eos against /463 kernel bounds.
Last official job 2: obsolete v1 control still queued; stock v2 control (#70839a3) dispatches first once slot clears.
Parity result: stock_eos subproc is 32/32 bit-exact across all arrays; sparse_2048 cuts cu_seqlens 17222->10 (1722.2x) with 32/32 active target/mask parity (masked pad tgt differs on 9 padded windows).
Current step: run exact /463 _block_bounds+_far_index tile audit and 8-rank ABBA StageLoader+GIL benchmark (n_workers=2, p_extra=0.30, T=32768).
Next: record ABBA + kernel-tile findings on #8d35d18, check tokenizer audit completion, and monitor job 2 for stock v2 dispatch.
