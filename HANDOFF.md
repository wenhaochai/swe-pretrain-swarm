Hypothesis #e5807f9: byte-capped IPC retains per-rank order and can cancel a producer cooperatively.
Last official job 2: v1 control remains queued; prepared v2 control is next, no new official run.
Transport-only synthetic producer process, parent simulating eight consumers, 64KiB mailbox/rank.
Require exact replay, progress despite paused/oversized ranks, and active-producer cancel under 2s.
Next: record result before any integration with actual TRAIN/extra gzip streams.
