# Disperse repeat visits to the same session

Builds-on: sr-51/mtp-stratified-ties@1812f2f6a (matched evaluation infrastructure only) and sr-51/role-prior-quality@df3b73b72 (stock args8 controls). No MTP change, no role-prior correction. In epoch e the stock one-window sampler chooses (hash + e) mod n on the half-overlapping grid of n windows in a long session. Test (hash + k*e) mod n; choose k as the first coprime at or above round(0.382 n), minimum 1. Epoch zero, short-session behavior, tail anchoring, warmup, repo inclusion masks, and model are unchanged. For a session included in every epoch the full-cycle window multiset is identical. With subsampling or a finite budget the actual token content differs, intentionally; this is a data coverage test, not a permutation of identical training targets. At production sequence length the effect may be much smaller.

Two fresh actual single-pass Inkling fits, seeds 2/3, 128 steps V512 D48 T256. Pinned controls never initialize fits. Require both pooled held-TRAIN argument BPB deltas negative; report all scores, wins and a paired-repo interval on the reused 48-repo panel. Passing warrants replication, not immediate GPU promotion. Scorer must verify same tokenizer and saved prior per seed, and reproduce control scores. Existing top-k MTP unchanged. Tiny synthetic bin tests check full-cycle equality incl eligibility on aligned/unaligned tails plus short docs. `python -IB screen_cycle.py prepare NEW_OUT PRIOR_QUALITY_ROOT`; `train OUT SEED` and `pair OUT SEED` per seed, then `report OUT`. The inherited 'bridge' label means this cycle treatment only.

## Result: both seeds pass on held TRAIN; check production exposure first

| Seed | Stock BPB | Dispersed BPB | Difference | Repositories improved |
|---|---:|---:|---:|---:|
| 2 | 4.110149 | 3.927335 | −0.182814 | 39/48 |
| 3 | 4.176008 | 3.962796 | −0.213211 | 41/48 |

Both matched checks passed on 1,536 sampled targets per seed, representing 1,013,743 argument bytes. Mean paired change −0.198013 BPB; descriptive 95% paired-repository bootstrap interval [−0.252211,−0.147315], conditional on this reused panel and these two seeds. The small fixture revisits sessions much more often than an official hour may. The official control log shows cursor epoch 0 at steps 564 (fraction 0.254) and 1780 (0.569); it finished at 2170. No end cursor was printed. The treatment is **identical to stock for epoch 0** at every stage length. Before any official promotion, verify a representative timed-length run actually consumes changed bins (not merely prefetched ones); then replicate on new repositories/seeds with representative exposure. If no update consumes changed bins the treatment cannot improve that run.
