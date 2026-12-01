# Inkling cross-pass message mixing

## Ordered accumulation: CPU equivalence passed

For the CPU-tested variant, import `message_attn_res_all` from `ordered_mix.py` instead of the original Inkling function. The output accumulator is a new tensor, not an input or a persistent cache. Each FP32 multiply and add uses the reference order. Run `python -I -B check.py /opt/start/arch/inkling_2_mini/model.py --ordered`.

Two fresh processes reproduced exact outputs and gradients on four state counts and identical nine-step miniature model loss traces. Operator forward/backward was 1.044x and 1.032x faster; full-model CPU throughput was 3.759 → 3.803 and 3.560 → 3.587 steps/s. These small differences do not establish a GPU or end-to-end gain. Test on H100 before deployment.

## Batched GEMM: failed CPU equivalence

`message_mix.message_attn_res_all` has the same signature as the supplied Inkling 2 Mini operator. It changes only the weighted sum of previous states to a token-wise FP32 batched matrix multiplication. **Do not substitute it in a timed run yet:** it failed the equal-step loss check. A batched GEMM can change rounding and the backward accumulation order.

Run `python -I -B check.py /opt/start/arch/inkling_2_mini/model.py` from the campaign environment. Expected for this snapshot: final assertion fails. The script compares outputs and input/query gradients on 1, 2, 3 and 5 states, times operator forward/backward on 2,048 tokens at width 512 with 24 message queries and two states, then trains the supplied 12-layer, 3-pass model at reduced width for nine identical synthetic CPU SGD steps. Timing is single-thread, excludes first training step, and reverses arm order. No GPU, data-derived weights, or dev data are used.

On this run the operator was 1.46x faster, but whole-model steps/s were 3.76 vs 3.81 and maximum absolute paired loss difference was 0.28282 (limit 0.002). The isolated gradient test alone was not sufficient. Results and measurements are in `attempt.json`. No speed or quality claim for H100.

## Scoring only: tile the value accumulator

`score_mix.py` has the reference signature and requires `torch.inference_mode()` or `torch.no_grad()`. The score GEMMs are not tiled. Only value products and sums are tiled in 256-token slices into the same BF16 output layout. The full BF16 result still scales with sequence length. Do not install this function on the training path.

Run `python -I -B score_check.py /opt/start/arch/inkling_2_mini/model.py`. Twenty CPU shape/state pairs matched both values and strides exactly. At 4,097 tokens, width 512, two states, 24 queries, two fresh process orders gave reference/ordered/tiled peak RSS increases of 595/405–406/133 MiB. Median forward times were 179–187/149–151/114–117 ms respectively, with identical output hashes. This is one operator on one CPU thread, not 32K scoring or H100 time; no change to the pending training archive.

**Does the operator improvement transfer to the scorer?** `python -I -B scorer_check.py /opt/start/arch/inkling_2_mini/model.py` exercises the supplied logits interface at reduced width (64), with 513 synthetic tokens, two documents, all 12 physical layers and 3 core passes. All 262,656 logits matched; suffix, prior-document and replay checks passed. Zeroing cross-pass messages changed logits by up to 5.171875. In two fresh CPU processes the reference/tiled whole-logits medians were 353.3/355.1 ms and 358.2/363.8 ms. No whole-scorer speed gain here; use tiling as a memory candidate, not a default speed optimization.

**Composition with `sr-53/inkling-score-head@050bb12`:** run `python -I -B head_composition.py /opt/start/arch/inkling_2_mini/model.py /path/to/pinned/score_head.py`. All 4 variants produced identical `nanotb.bpb.token_bits` arrays over 385 real train IDs (cap 257, two overlapping windows, V128256, width 64). On a single CPU thread, across two fresh-process orders reference-mix/original-head took 1089–1116 ms; reference-mix/compact-head 995–997 ms; tiled/original 1088–1102 ms; tiled/compact 997–1006 ms. These are medians of 3 calls. Compact head accounts for the repeatable gain. No clear whole-process peak RSS separation (1018–1039 MiB); do not confuse the smaller returned tensor with peak memory savings. No dev data, GPU, or changes to submission.

**Generate one layer's messages at a time (inference only).** `lazy_score_mix.message_attn_res_all` returns an object implementing integer layer indexing, **not a tensor**; use only with the supplied loop’s `all_msgs[li].unbind(0)` access pattern. The probabilities are still computed at full shape, but only the requested layer’s BF16 values are generated. Holding all layers in a list would defeat the memory saving.

`python -I -B lazy_check.py /opt/start/arch/inkling_2_mini/model.py` checks hashes and measures sequential layer access (not downstream layer compute). D512/N4097/24 queries: isolated peak RSS increase reference/tiled/lazy ~600/136/64 MiB, median times 184–196/139–141/85–86 ms, identical messages. With the full reduced-width scorer D64/V512/T513, all 262,656 logits matched but single-process medians were 371/363/388 ms. Memory fallback for long inference windows, not a demonstrated full-scorer throughput win. No H100, dev or pilot changes.

**32K context:** append `--full-context` to `lazy_check.py` to test the same operator at N32768/D512 against the existing tiled implementation. In two fresh-process pairs all 402,653,184 BF16 outputs had identical hashes. Tiled/lazy peak CPU RSS increases were 799/269 and 798/268 MiB. Elapsed medians were **1.06/5.30 s** (tiled first) and **10.10/5.70 s** (lazy first): ordering reversed, so no timing advantage is established. This test does not measure full-model memory or H100 performance; the untiled baseline was intentionally omitted.
