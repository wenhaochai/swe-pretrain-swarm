# Preregistered: transfer the 12→18 schedule to T512

Reuse the fixed four held-out training-repository panels, native pools, tokenizer-fit inputs, role weights, and the 4-rich + 2-unrestricted sampler from the T512 native-transfer manifest. Do not substitute any fresh rows. Same D64 architecture and three training arms as `sr-49/ink18-depth-ceiling@1d756cc5`. Fixed local window and lag extent 32; full layers attend causally to as many as 512 positions within a document. All arms score at 18 layers, with no adaptation. Seeds 101, 202, 303, 404. Only `seq_len` and the prescribed T512 data/panel are changed from the earlier T128 depth comparison; this is not a causal between-context comparison.

* Full baseline: 110 updates, 337,920 input tokens, 1,980 block visits (330 full-attention visits).
* Progressive: park middle layers 6..11 on updates 1..36, then restore for 86 full updates. 374,784 input tokens, 1,980 block visits (330 global).
* Equal-data control: 122 updates at 18 layers, 374,784 input tokens, 2,196 block visits (366 global), exactly the progressive arm's draws and learning-rate schedule.

Report both paired comparisons across all seeds. Primary transfer criterion: all four progressive-minus-110-step-full equal-repository tool-argument BPB deltas negative and mean within-seed byte-pooled delta nonpositive. The 122-step comparison is reported unconditionally. Check initial tensors, draws, restoration, manifest, causal and stateless checks; no early selection or wall-speed claim. CPU only, 2 single-thread workers, 2h time limit; no weights, corpora or tokenizers stored. A timeout is incomplete, not a failed quality gate. Training-only, not official dev evidence. This does not alter either GPU recipe or the dispatch gate.
