# Stock-forward AttnRes backward scheduling

Builds-on: `sr-56/d-prod-ar-replay@a99bae991` and `sr-69/exp08-inkling-noloop-60m@89eb75f5`.

Candidate: run 4 rather than 16 groups of 8 rows per stock Triton backward program. The stock forward, RMSNorm, checkpointing and scorer remain untouched. More independent programs compete against greater partial-gradient storage and reduction cost. No speedup or official BPB is assumed.

## Why keep the stock forward?

Replicated the first update of the held seed-5657 probe. In block index 1 the incoming residual, history, and all FP32 depth-mix values were identical. Only one of the prenormalized MLP inputs rounded differently. Stock RMSNorm produced 1.6210936307907104; the interpreted fused norm produced 1.62109375, exactly the BF16 midpoint. Round-to-nearest-even yielded 1.6171875 vs 1.625. The row mean-square-plus-epsilon differed by one FP32 ULP; supplying the stock value to the interpreted reciprocal square root removed every BF16 difference in the local tensor. Replacing that single BF16 entry with the stock result restored all 12 block outputs exactly and initial loss to 5.97923660 (unmodified tiled: 5.97741318); final post-norm hidden still differed by at most 2.39e-7. Evidence for the **first batch's forward divergence**, not proof that the three-update quality gap has a single cause or that the same rounding occurs on H100. The fused branch remains on hold. Reproduce: `python -IB diagnostics/counterfactual.py`. No argument text/fixture or weights are shipped.

## Timing design

The new arm changes only `inkling_attnres.BWD_TILES` within backward: 128 to 32 input rows per program. At S2, D1024, three queries: FP32 query partials grow from 3 to 12 MiB per call, and the final reduction groups 1024 rather than 256 partials. State gradients do not cross group boundaries. The extra parallelism may or may not offset the larger reduction. Device preflight includes both tile lengths plus arbitrary output cotangents and nonzero queries at N=137. Require exact outputs and state gradients and query-gradient relative L2 ≤1e-5. Replay uses fixed S2 checkpoint policy, reset weights/optimizer/MTP/RNG, and four matched eleven-update blocks in stock/short/short/stock order. Exclude three warm-ups per block only for timing; report max-rank step time in both orders, peak allocated GiB, max matched loss and train-argument BPB gap. Abort before the fresh scored fit if the observed gap exceeds 0.005. No fused AttnRes or altered forward in this payload.

## Local gates (not GPU measurements)

| Check | Observed stock 16 vs short 4 |
|---|---|
| Staged `tile_preflight.check`, Triton interpreter, N137 D1024, four depth/query combinations | Output and state-gradient max abs **0**; worst query-gradient relative L2 **9.05e-8** (limit 1e-5). |
| Same three-update D32 fit as the rejected fusion; 72 interpreted backwards per arm | All three training NLLs and all four held-TRAIN BPB readings identical; BPB **8.57227006 → 7.80720865**, 225 argument bytes. Max paired delta **0.0** (limit .005). |
| Actual trainer, eight CPU/Gloo ranks, reduced shape, eager operator math | Four eleven-update loss sequences identical; every arm **5.66583652** TRAIN argument BPB over 1,530 bytes. Fresh two-update checkpoint reloaded through the private scorer import; Unicode roundtrip, prefix and repeated-call checks passed. |

Reproduce the interpreted fit and masked-tail checks with `python3 -IB diagnostics/check_schedule.py ../d-prod-ar-replay fit` and `group` in place of `fit`. The CPU runs do not measure H100 timing or official dev quality. Judge archive: 12 source/config files from `job/`, 74,552 bytes; SHA-256 in `attempt.json`.

### Common S2 checkpoint admission

The earlier staging retained the old six-arm replay's requirement that *no checkpointing* must fit. This four-arm comparison has no such requirement. Before touching training data, probe stock and short tiles at peak shape from the same RNG state, accepting only if both schedules on every rank use at most 62 GiB allocated. If either fails the cap or raises OOM, retry a shared split policy, then whole-core-layer checkpointing. A non-memory exception is fatal. No change to checkpoint policy across matched blocks. Setup cost counts. `diagnostics/check_common_policy.py` passed six injected two-rank Gloo cases, including a remote short-tiles-only margin failure, all-policy OOM and compiler failure. This tests decisions, not actual GPU headroom.

Trajectory admission uses the largest difference between **any** two blocks at a matched update (and between any two aggregate TRAIN argument BPBs). A reference-only check could accept reverse-order deviations of +.004 and −.004 around block 1, even though that pair differs by .008. Both synthetic cases now fail the unchanged .005 tolerance, and mismatched checkpoint flags/byte counts are rejected. Replaying the recorded eight-rank CPU control still gives both gaps exactly zero. See `diagnostics/check_replay_gate.py` (pass the trainer's `replay.json`).
