1. Builds-on: sr-54/data-ink-v1-control@892a4d4f3; stock compiled MLP vs activation budget .75 on the same current v1 model and checkpoint policy.
2. Job 2 queued (unchanged control); paired 900s diagnostic staged only. This replaces the cancelled job 1 design on its obsolete model.
3. Gates before timing: same input/output + seven VJPs, inference tensors, plus short segmented full-model logits on the GPU path. Worst-rank relative L2 must be <=.003.
4. Compare synchronized full updates by stage/T/B; exclude first 8 steps, profile cycle containing step 25, and incomplete cycles. CPU reduced logits and synthetic reducer passed; no H100 performance measurement.
5. After job 2 terminal, archive its evidence and recheck data_ref version and payload hash before launch. Mixed trajectory score cannot identify a winning compiler arm.
