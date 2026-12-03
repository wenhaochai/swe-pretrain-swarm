# Selected-row residual fitting on job5: CPU functional parity

**Yes, within floating-point tolerance, not bit for bit.** On a tiny deterministic job5 model, projecting only selected predictor rows matched both the public `_M.logits` probabilities and a dense reference. The largest absolute probability difference was **6.08 × 10⁻⁸** (rounded up). The fitted float32 bias differed by at most **2.98 × 10⁻⁸**. Two local runs produced byte-identical `aggregate.json` files.

## What was compared

`parity.py` imports the unmodified job5 `Inkling2Mini`, `CopyTikTok`, `doc_boundaries` and `_M`. It initializes two real layers, width 32, a 265-class head, and a nonzero Hydra memory projection; seed 4605, eval mode, no gradients, CPU, one Torch thread. The three chat texts and the tokenizer vocabulary are generated in the script. No checkpoint, corpus, optimizer, or judge job is needed.

1. **Public oracle:** call `_M.logits` on each judge window, softmax all positions over the full vocabulary in float64, then take the labeled targets. Cross-check those targets' negative log probabilities against real `nanotb.bpb.token_bits` (float32 log-sum-exp; maximum difference 8.78 × 10⁻⁷ bits).
2. **Dense reference:** independently call `hidden` and `F.linear` with the native `[vocab, hidden]` head weight, not `_get_head_t`. Compare every logit and probability to the public result before masking.
3. **Selected-row fit:** build the same causal hidden sequence including all context, gather only predictor rows, then apply the deployed CPU head in chunks of 1, 3, 8 or 1024. For each chunk compare logits and the entire probability vector, not just the observed class. Accumulate integer observed counts `O` and float64 expected counts `E`; fit `0.5 * log((O+1)/(E+1))`, cast to float32. Compare counts, expected vector and bias per window and pooled across sessions. The sparse path alone never allocates window-by-vocabulary probabilities or logits; only the oracles do. This is not a memory or throughput benchmark.

There were **33 selected targets** across 10 overlapping windows; expected mass was **33.0**, all observed counts matched exactly, and maximum absolute expected-count error was **5.80 × 10⁻⁸** (rounded up). The largest sparse projection actually used 11 rows. Five windows, including an entire no-argument session, selected nothing: no projection, zero counts and zero standalone bias. See `aggregate.json` for tolerances, measured maxima and source hashes.

## Alignment and state checks

- The test uses the judge's incremental decode offsets, assistant/tool/argument span functions and last-character mask, checked against independently located literal byte ranges. A multibyte `é` exercises shared character offsets. A token merging a space with the argument's opening `{` is **included**; a token merging the argument and shell closing braces `}}` is **excluded**. A tool-shaped string in a user turn is not an assistant argument.
- The public wrapper advertises `bos_id=None`, even though the tokenizer has a BOS ID. There is **no automatic prepend**. Sessions with and without a literal BOS have no prediction for token zero. Window length is 48, stride 24. Target `j` uses local predictor row `j-lo-1`; overlap is context, not new fit mass. The test checks that every labeled target is selected exactly once. Packed EOS tokens use job5's actual boundary convention: the new document starts **after** EOS, not at EOS.
- At scoring time the learned vector (range −0.1422 to +0.8325) is added to **every** row from `_M.logits`; no scoring mask, labels, or online updates. Replacing a future suffix changed later outputs but not the prefix. Scoring the post-EOS document alone, changing its batch neighbor, and replaying a probe after unrelated calls all agreed with their calibrated references: maximum logit difference **0** in each check. These are functional probes, not a proof for all inputs.

## Which head this establishes

Job5 returns final-normalized **float32 hidden on CPU**, despite the `hidden` docstring mentioning BF16. Parts of the trunk use BF16; the CPU **head** does not. `_get_head_t(h.dtype)` caches the detached weight cast to that dtype, transposed and contiguous. `_M.logits` uses `(h_chunk @ W_t).float()` with up to 4096 rows, returning `[B,T,V]` float32. There is no output bias, temperature or logit cap in this head. Softmax and the fitted bias above are study operations outside the raw wrapper. Changing matmul row count can change FP32 rounding; the probability and count comparisons use explicit absolute tolerances, not bit equality. The tiny fixture tests selected-row chunking, not the public wrapper's 4096-row boundary.

**GPU/BF16 is not established.** On CUDA the final hidden is BF16 and the transposed head is cast to match. The wrapper probes `torch.mm(..., out_dtype=torch.float32)` with float32 output storage; if unavailable it uses `(h_chunk @ W_t).float()`, which can round to BF16 before widening. An always-FP32 linear projection is not an exact substitute. No GPU, production checkpoint, large-vocabulary benchmark, or quality effect was tested. Job5 was not modified; this study does not deploy a bias.

## Reproduce locally

With Python, PyTorch, NumPy, tiktoken, the job5 source and local `nanotb` judge source available:

```sh
python -I -B /workspace/rescal-head-parity46/parity.py \
  --job5 /workspace/inkling2-hydra-sysmacro46 --judge /task \
  > /tmp/rescal-parity-replay.json
cmp /tmp/rescal-parity-replay.json /workspace/rescal-head-parity46/aggregate.json
```

The script exits nonzero on a failed assertion and emits JSON only after all checks pass. Exact file comparison is for the same sources and environment; across machines use the script's numerical assertions. The CUDA-enabled Torch build string in the aggregate identifies the package, not the execution device.
