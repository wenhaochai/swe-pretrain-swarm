Hypothesis #e5807f9: byte-capped IPC retains per-rank order and can cancel a producer cooperatively.
Last official job 2: v1 control remains queued; prepared v2 control is next, no new official run.
Transport-only synthetic producer process, parent simulating eight consumers, 64KiB mailbox/rank.
Pass: 256/256 ordered synthetic records; 512KiB shared payload; paused/oversized peers replayed; cancel 0.082s.
Next: measure real TRAIN/extra record size and lag distributions before choosing a production slot cap.
