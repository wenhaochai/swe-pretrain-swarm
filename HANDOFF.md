Hypothesis #5ebc4a6: bounded dispatch with private replay preserves order without blocking other ranks.
Last official job 2: v1 control queued; next official run remains own v2 baseline, no score yet.
Pause rank 0, limit queues to two texts per rank, detach/replay on overflow, compare stock ordered texts.
PASS: peers finished before rank 0 resumed, only rank 0 detached; parity 128/128, bytes 26.86%/28.15% of stock.
Next: test byte-bounded interprocess transport and early cancellation before any trainer integration.
