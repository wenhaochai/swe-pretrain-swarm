# Does clipping the per-head value RMS at one help? (81ff111)

Two fresh 96-update CPU fits of the capped 24-layer native trunk versus stored uncapped eighth-O endpoints. Matched initial tensors, tokenizer bytes, all 96 batches, and held argument-byte counts. These are reused TRAIN fixtures, not official Dev. Each tuple is pooled all arguments / first four calls / later calls.

| Seed | Bytes | Uncapped | Cap | Δ all (95% paired-session bootstrap, conditional on fits) | Sessions better | Cap binding |
|---:|---:|---|---|---|---:|---:|
|23|171816|3.379235 / 2.581082 / 3.406582|3.390308 / 2.602383 / 3.417306|+0.011074 [−0.004429,+0.026509]|7/12|57.19%|
|1|174255|3.340036 / 2.853955 / 3.357807|3.340680 / 2.869809 / 3.357895|+0.000644 [−0.009558,+0.013982]|5/12|53.10%|

Binding is measured after training, pooled over token/head vectors in all 24 layers on one 1024-token fit prefix per fixture; not corpus occupancy. The cap was active but did not meet the joint improvement rule on either fixture. No official launch.
