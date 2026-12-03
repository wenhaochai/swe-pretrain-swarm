# Selective core checkpointing (#52feac7)

On three matched SGD updates with synthetic multidocument inputs (24 layers, D32, T96), logits, losses, all parameter gradients with matching presence, and post-update parameters matched the reference at zero absolute and relative tolerance. The process exited 0.

| Core layers split-checkpointed | Checkpoint calls per update | Unique nonparameter saved storage (bytes) |
|---:|---:|---:|
|18|36|33,793,402|
|12|24|42,772,090|
|0|0|60,224,122|

Storage and call counts were the same at each step. Bypassing six layers traded 8,978,688 additional saved bytes for 12 fewer checkpoint calls. This is a CPU saved-tensor measurement, not peak allocation, H100 throughput, or official quality. Before promoting, measure feasibility and steady-state step time at actual training shapes with optimizer and loss working memory present. Job 1 does not include this change.
