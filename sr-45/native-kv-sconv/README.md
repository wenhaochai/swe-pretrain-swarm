# Does isolating 4-tap K/V causal short conv improve the 24-layer eighth-O trunk? (794460d)

Two newly fitted 96-update CPU models versus stored eighth-O controls on the reused seed-23 and seed-1 TRAIN fixtures. Zero-initialized `[4, 1, KV*hd]` FP32 depthwise causal filters (`wd=0` AdamW) applied to K and V before K-norm and RoPE, isolated at `<eos>`, with unshifted FFN. Matched initial hidden activations, tokenizer bytes, all 96 packed batches, and held argument-byte counts. Tuples are pooled all arguments / first four calls / later calls.

| Seed | Bytes | No SConv | K/V 4-tap SConv | Δ all (95% paired-session bootstrap, conditional on fits) | Sessions better | Max / mean \|tap\| |
|---:|---:|---|---|---|---:|---:|
|23|171816|3.379235 / 2.581082 / 3.406582|3.387009 / 2.610497 / 3.413615|+0.007774 [−0.004139,+0.021776]|3/12|0.3218 / 0.2074|
|1|174255|3.340036 / 2.853955 / 3.357807|3.325064 / 2.848660 / 3.342481|−0.014972 [−0.026362,−0.002329]|10/12|0.3041 / 0.2030|

Seed 1 cleared the −0.01 / 8-session screen across both early and later spans, while seed 23 moved positive (+0.0078, 3/12). Because our registered rule required both fixtures to pass, this isolated 24-layer variant was not promoted directly to GPU from this 96-step CPU screen.
