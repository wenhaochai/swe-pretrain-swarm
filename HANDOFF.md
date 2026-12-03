Hypothesis #8d35d18: per-rank subprocess ExtraWindowStream + sparse 2048 tail pad removes GIL contention and 1-token EOS cu_seqlens storms.
Last official job 2: obsolete v1 control still queued; stock v2 control (#70839a3) dispatches first once slot clears.
Current step: stage extra_stream.py + deterministic parity/cu_seqlens fixture separating SPSC transport from tail-padding policy.
Expected result: 100% literal parity for stock_eos transport; 100% active target/mask parity + >50x padded max cu_seqlens drop for sparse_2048 (masked pad tgt IDs differ by construction).
Next: commit/push branch, run audit_parity.py on /data/train, then decide whether transport-isolated CPU ABBA timing is warranted.
