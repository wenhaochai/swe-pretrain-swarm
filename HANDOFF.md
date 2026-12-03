1. Builds-on: sr-54/data-ink-v1-control@892a4d4f3 and sr-54/d-inkling-cut-pair@6c723eebb. Group D returns to exact-math kernel speed on current data_ref.
2. Owner identifies sr-54 job 1 as accidentally cancelled. Its archive uses the prior trunk: port, do not reuse it unchanged. Job 2 (15m v1 control) occupies slot.
3. WIP: compiler cut 1.0 vs .75; extended gate checks output, seven VJPs including post_mlp_scale, and inference tensors. CPU eager reference self-test passed and both injected failures were detected.
4. Integrate stock/candidate into identical reference updates, compare synchronized max-rank ms at equal T,B, excluding warmup, compilation and stage-local profile step 25. No H100 parity, memory or timing result yet.
5. Verify current reference and run CUDA gate including full inference path before adopting anything. Early-extra screen staged, not next in Group D queue.
