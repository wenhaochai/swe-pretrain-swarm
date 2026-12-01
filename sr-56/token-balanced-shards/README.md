# Keep contiguous retokenization shards, balance by source-token length

Claim #82666e1. Builds-on: sr-56/fasttag-900@ce8d0e0b (same `_fused_worker_pass1`, `_fused_worker_merge`, training codec and labels), ultimately sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159. Test design follows sr-56/cold-preprocess-factorial@041a6d12. Optional standalone module, not added to any submitted or prepared archive.

`token_bounds(lengths, workers)` partitions the ordered selected docs into exactly `workers` nonempty contiguous ranges. For use in `run_pre_cuda_fused_setup`, replace only the `np.linspace` for `bounds` with `token_bounds(src_offs[doc_indices, 1] - src_offs[doc_indices, 0], eff_workers)`. It targets equal cumulative source lengths, not a different order, selection, filtering, tokenizer or training policy. One very large document cannot be split. Zero-length inputs are supported; requires at least one selected document per worker.

**Measured comparison.** Two contiguous 128-document crops from `/data/train` chosen by seeds 56/57; count vs token cuts in two fresh processes per pair with order reversed across repeats. Two fork workers on this CPU sandbox. Clock includes selecting cuts, pool creation, actual decode/encode/tag/spool, output allocation and parallel merge, shutdown and join. Excludes tokenizer fitting/loading, decoder/tagger construction, selection of the input documents, verification and training. Fresh process does not imply cold filesystem cache. The full64 diagnostic is computed outside the timer. For the module timing the source lengths are already available; selected-length indexing, prefix summation and cut selection are timed.

| Crop seed | Repeat | Count s | Token-balanced s | Ref / candidate |
|---|---:|---:|---:|---:|
|56|1|2.233|1.958|1.140×|
|56|2|2.634|2.819|0.934×|
|57|1|2.237|1.850|1.209×|
|57|2|2.930|2.619|1.119×|

Moving the split from 64 to 70 documents reduced the largest worker's source-token load on both crops. Median paired speed ratio **1.129×**, with one regression. Across the entire training split the **calculated**, not timed, largest of 64 shards falls from 33,816,646 to 32,390,479 source tokens (−4.22%). The short run may select fewer documents dynamically; this full-split calculation is not a production step-rate or end-to-end estimate. Do not change the frozen short-run control. First measure actual worker/merge time and tail imbalance on the intended CPU allocation.

**Reproduce** with `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false NANOTB_ROOT=/task`. Run `python3 -I -B check.py TRAINER TRAIN_FIT_CODEC --seed SEED --arm ARM` in fresh processes using seeds 56/57 and `count`/`tokens`; save stdout as `balanced-SEED-REP-ARM.log`. Seed 56 begins count-first, seed 57 tokens-first; reverse both for repeat 2. The train-only diagnostic codec was fit by the short parent (target 32768, 1024 fit docs, seed 56, max_mb=24); do not ship it. Use `--replay` once per seed/arm and save stdout as `balreplay-SEED-ARM.log`. Then `python3 -I -B verify.py LOG_DIR` checks canonical digests over both merged byte streams, all document lengths, prompt and session hashes, and ordered fallback repos, plus eight weighted AdamW losses/final parameter bytes in a reduced 256-token model. Includes 1000 partition edge checks. No dev access, data-derived archive assets, H100 timing or judged BPB measurement.

All eight timing runs and four separate replay runs passed artifact checks (5,447,417 and 5,106,342 output tokens in the two crops). Both eight-update replays matched on every loss and final parameter digest.

**Prior art:** `sr-54/balanced-shards@c7ca517` (#4f2416e) introduced these source-token-balanced contiguous cuts before this branch. This is an independent replication on two workers, not a new partitioning method. Their four-worker real-train stage measured 1.107× median paired; neither experiment times the 64-worker production stage.
