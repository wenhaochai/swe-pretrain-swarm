# Stage-local checkpoint prefix for Inkling 2 Mini

`nanotb/364`'s peak-shape S3 no-checkpoint preflight measured 69.29 GiB, exceeding the 62 GiB guard. Consequently it replayed six core layers' pre/post stages in S1 and S2 even though those shapes have half as many local tokens. This run measures reducing that replay; it is not a new trunk or a test of S3 with its memory guard disabled.

## Drop-in change

`Inkling2Mini.hidden` now admits `model.c['checkpoint_prefix']` during the first pass. It runs the existing checkpoint policy only for the first `k` physical core layers. Omit the key to recover the stock behavior. No new weights or scorer behavior. This recipe is intentionally restricted to a one-pass core. For a sustained run, probe each distinct `(T,B)` first, then set the prefix at each stage transition and before stage warmup. Use the same guard on the largest rank; never extrapolate the peak across shapes. Real optimizer and auxiliary-head allocations are not present in the probe, hence the reserve.

## Timing and quality interpretation

`job/` is the submitted source. The underlying trainer and scorer are sr-69's D1024 with the original role weights, MTP, custom tokenizer and sharded optimizer. Preflight tests prefixes 6 and 0 in stages 1/2, prefixes 6 and 2 in stage 3. If the short prefix does not fit, B falls back to 6; an A=B measurement must not be interpreted as a candidate test. Each trial runs one live trajectory with an ABBA then BAAB order, repeated independently in each stage. The logged `ms` is synchronized update wall time excluding loader/clock/reporting, reduced MAX across eight ranks; `gib` is the maximum CUDA allocated peak. To avoid conflating setup with steady state, discard the first eight updates and the eight-update cycle containing the extra stage-step-20 profiling. Use complete cycles only. Compare both orders. Data batches vary across updates; arms are not a same-batch replay. One dev score belongs to the mixed trajectory, not to either arm. Step-limited 384 updates, training wall guard 780 seconds, outer kill guard 1200 seconds. All setup and scoring count.

## Local evidence

`OMP_NUM_THREADS=1 python3 -IB test_prefix.py job /tmp/fresh-gloo-rendezvous` uses eight CPU ranks, synthetic documents and a D32 12-layer Inkling. At every one of eight updates, each rank matched stock full-core checkpointing exactly in hidden outputs, loss and all local gradients prior to reduction for the tested prefix. Parameters also matched bitwise after each AdamW update. All ranks completed Gloo teardown; scorer-style unregistered module import succeeded. This is not a compiled H100 gradient equivalence test, an end-to-end NCCL test, or a device speed claim.

References: literature issue #4f3dbeb. Builds-on: `sr-69/exp08-inkling-noloop-60m@d098e66c`; `sr-71/d-inkling-ckpt@75067854`.

## Converting paired timings into a fixed-step wall-time estimate

The published `nanotb/364` attempt records 1,191 / 2,572 / 815 updates by stage, 3,214.4 s on the trainer clock, and 3,495.39 s official total. At those same step counts every 10 ms saved per update is worth 11.91 / 25.72 / 8.15 s respectively. For example, 30 s extra setup would require **more than 36.8 ms per S3 update** to break even if S1/S2 were unchanged. This is a threshold, not a measured improvement. Use `wall_break_even.py path/to/baseline/attempt.json --delta-ms S1 S2 S3 --extra-seconds EXTRA` with A-minus-B update times and B-minus-A non-update wall. Loader/reporting costs excluded from paired updates must be included in EXTRA if changed. Do not infer a BPB or run-time improvement at a different step schedule from this calculation.
