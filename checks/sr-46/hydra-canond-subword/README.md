# Does adding Canon-D help a trunk that already has hashed depth memory?

Yes on these two short training-only tests; the subword improvement is smaller. Canon-D adds an unscaled, zero-initialized four-tap causal residual to **each** of the gate and up projections before SwiGLU in every layer. It adds 4,608 weights to the six-layer width-32 trunk but leaves depth reads, memory rows (4096) and memory width (160) unchanged. This is not the earlier H5 arm, which also changed block size.

| Panel | Seed | Hash only | Hash + Canon-D | Paired Δ BPB | Repos improved |
|---|---:|---:|---:|---:|---:|
| Bytes, 9,059 held-out argument bytes | 46111 | 3.190413 | 3.166792 | −0.023621 | 16/16 |
| Same byte panel | 46112 | 3.075764 | 3.056275 | −0.019489 | 15/16 |
| S2 subwords, 3,924 held-out argument bytes | 46211 | 3.109107 | 3.100398 | −0.008709 | 13/14 |
| Same subword panel | 46212 | 3.065989 | 3.063428 | −0.002561 | 9/14 |

Each control exactly reproduced the archived per-repo bit sums. Identical initial logits and identical batches within each pair. Both trained arms passed prefix-perturbation tests; the byte harness also checked EOS and packed window isolation. All taps were optimized with the same AdamW settings as shared parameters here. Production optimizer, throughput, memory, and dev accuracy have not been tested for the combination. This does not change either official archive.

`run.py` trains the subword arms; `../hydra-canond-byte/` has the byte arms. Set up the original Stage-5 workspace as for `../hydra-bperows` and run `python3 -I -B run.py NEW_JSON`. `python3 -I -B check.py paired.json ../hydra-bperows/paired.json` validates data mass, trained lag norms, and paired subword comparisons.
