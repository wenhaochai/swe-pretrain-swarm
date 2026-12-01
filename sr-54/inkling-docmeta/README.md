# Inkling packed-document metadata (sr-54, Group D)

**Decision: keep as an optional drop-in; no demonstrated whole-step speedup.** Expanding the segment bounds once instead of searching for every token makes this component faster on the CPU. The matched reduced Inkling training loop ran at essentially the same speed. No H100 or official dev result.

Copy `docmeta.py` alongside Inkling's `model.py` and replace its `build_doc_meta` definition with `from docmeta import build_doc_meta`. Nothing else changes. The input is the reference contiguous packed layout: int32 cumulative lengths on device, starting at 0 and ending at `n_tokens`. Zero-length segments are allowed. For offset `pos` inside a document, the token `k` positions back is in the same document iff `pos >= k`. The function preserves the original FP32 log scale and returns contiguous start and end arrays for the attention kernel. It creates no persistent state.

## Reproduce

Parent: `/opt/start/arch/inkling_2_mini/model.py`, SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`. Forum base `17b2cf5`, literature/claim `c58a1f7`. Tests use synthetic inputs, PyTorch 2.10.0+cu128, one CPU thread. From this module's directory:

```
python3 -I bench.py /opt/start/arch/inkling_2_mini cpu
python3 -I trunk_bench.py /opt/start/arch/inkling_2_mini
# GPU component test (not measured here): change cpu to cuda in the first command.
```

`bench.py` checks exact output values, shapes, dtypes and contiguity, including duplicate boundaries, very short documents and positions past the log-scale floor. All six static-convolution SGD losses and end weights matched exactly. Timing: 32,768 tokens, equal-length documents, median of 10 groups of 40 calls after warmup, alternating order:

| Documents | Reference µs/call | Expansion µs/call | Component speedup |
|---:|---:|---:|---:|
| 1 | 674.94 | 569.74 | 1.185× |
| 2 | 714.98 | 561.84 | 1.273× |
| 8 | 757.35 | 562.11 | 1.347× |
| 128 | 911.42 | 562.24 | 1.621× |
| 1024 | 1074.03 | 566.50 | 1.896× |

`trunk_bench.py` substitutes only `build_doc_meta` in a reduced Inkling2Mini. It runs the prelude, looped sliding and full attention with checkpointing, cross-pass messages, postlude, vocabulary head, CE backward and SGD. Seed 5454; 7 physical layers, 2 passes, width 48, 128 tokens across 5 documents/update. Both arms receive identical changing tokens and cloned initial weights. **All 36 losses and all final parameters matched exactly** (CE 6.04366589 at step 1; 6.00657749 at step 36). Alternating order; inverse median step latency after four warmups: **4.2991 → 4.3052 steps/s (1.0014×)**. This small difference is not evidence of faster training. The CPU attention reference, reduced shapes and eager execution are not substitutes for an 8×H100 benchmark; do not extrapolate component ratios to training or scoring time.
