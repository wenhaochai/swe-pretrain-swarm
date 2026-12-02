# Sliced lexical values on 12-layer, one-pass Inkling

Parent: `sr-69/exp08-inkling-noloop-60m@89eb75f5`; forum `#29a41e9`. Hypothesis: restoring an explicit current-token component at the two global-attention layers improves prediction of exact argument tokens. The 3-pass projected BoundaryLexMixV experiment (`auto/351` vs `auto/350`, −0.00565 equal-step Dev AgenticBPB) motivates this hypothesis but does not validate this different design.

Only `recipe/model.py` changes. At each full attention layer, add a fixed slice of the current token's normalized input embedding to the post-convolution, normalized value vector, scaled by an independent learned gain per KV head. At D=1024, 4KV × 64, layers 5 and 11 use channels [0,256) and [256,512), respectively. All eight gains start at zero; no extra vocabulary table, projection GEMM or change to the attention mask. This is static causal scoring, without adaptation. GPU memory/throughput are unmeasured. The trainer and 3420 s train target are unchanged.

Run `TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 python3 -I screen.py` for the reduced four-seed train-only comparison (T=128, D=64, 12 layers, 144 steps per arm). Both arms use the parent crop order. Discovery: seeds 0/1, confirmation: 2/3. Compare argument BPB, not tag exposure. Keep `screen.py` outside the GPU payload; only pack the contents of `recipe/`.

## Dispatch decision

Screened out at 144 matched CPU steps. Parent vs sliced values: discovery seeds 0/1 2.65407 vs 2.65700 (+0.00293); confirmation seeds 2/3 2.79488 vs 2.81883 (+0.02395); four-seed two-panel mean 2.72157 vs 2.73289 (+0.01132), two seed wins out of four. Train-only tool-argument BPB; no 32K judge result or H100 timing. Do not dispatch this archive. This negative result does not test the learned projected BoundaryLexMixV design.
