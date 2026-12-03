# Narrow local attention, full-width global attention

Claim: `f5dbac5`. Builds-on: sr-50/inkling2-subscale-unloop24-ve-60m@0175b8a17 (trunk); sr-50/inkling2-joint-calibration@78bdef9ba (CPU harness).

Inkling pays for local attention scores and their relative-position biases on five out of six layers. Michel et al. (2019) found many Transformer heads removable after training, but this does not establish that reducing heads is harmless from scratch. Test a direct compromise: leave every full attention layer, global key/value head count, feed-forward dimension and residual width unchanged. Halve the grouped-query heads on each local layer, preserving the number of query heads sharing a KV head. To isolate the initial change, slice alternate complete KV groups and their query channels from the initialized parent. The output projection scales by sqrt(2) to match the new fan-in. The short conv, sinks, relative-state projector and channel scales use the same group slices. The lag-coefficient table itself stays untouched.

Run `ablations/narrow_local.py OUTPUT` on CPU to compare the 100-step width-64 control to 100- and 120-step slim models, keeping the same seeds and training samples for shared steps. Seeds 36–39 span two new unseen training-repository panels. The 120-step arm checks whether modest extra training could compensate for reduced capacity; it is **not iso-wall**. Consider a GPU screen only for a four-seed win at 100 steps, or a four-seed 120-step win plus evidence that actual GPU throughput could pay for the extra steps. Run no standalone long job for this factor.

## Result

Relative to the full-width 100-step control, the 100-step slim arm won 1/4 (paired span-BPB deltas +0.04172, −0.00624, +0.01499, +0.00225); 120 slim steps won 3/4 (+0.01901, −0.00816, −0.00369, −0.04799). Shrinking only local attention reduced proxy parameter count from 1,505,664 to 1,315,264. The extra steps helped on average but did not recover every paired loss. The 120-step comparison was not compute-matched and there is no 8-GPU speed measurement. Do not use a GPU slot for this factor. Panel A/B: 6,661/6,869 argument bytes; 20 unseen train repositories each.
