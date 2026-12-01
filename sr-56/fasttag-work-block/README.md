# Widen the work-matching block, or keep the short recipe's current order?

Preregistration #75e823c. Builds-on: `sr-56/fasttag-900@ce8d0e0b`, `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159`, and the source-offset planner methodology in `sr-56/batched-serpentine`. The latter preserved the permutation and measured CPU planning time. Here we intentionally change the permutation and ask whether the predicted slowest rank has appreciably less work. No change to the frozen recipe.

Actual hash-checked packer, causal-attention cost function and serpentine order function, production 12-layer window pattern. All 48,035 train offset pairs, in original Marin-token lengths, not the recipe's fitted BPE lengths. No metadata or corpus sampling, simulated 16 shard assignments and session hashes (two seeds); three epochs. Use all bins and require the exact padded multiset of bin indices to match. A rank takes its consecutive B/8 rows as in StageLoader. The unitless cost models variable-length causal attention area; it excludes projection, loss, optimizer, communication and input stalls. No train text or labels read, so per-step argument mix is unknown. No device concurrency or wall timing. Epochs here share underlying lengths; they are not independent datasets.

For each global update sum row costs per logical rank, take the largest of eight ranks, then sum across the epoch. Results below are medians over six paired plans per shape. P99 is the within-epoch 99th percentile of per-step max-rank cost divided by mean-rank cost, then median over plans. Do not read these percentages as trainer speedups.

| T × global B | Reduction in summed max-rank area, 64 → 256 | Range | P99 imbalance ratio, 64 → 256 |
|---|---:|---:|---:|
| 16384 × 16 | 0.770% | 0.756–0.800% | 1.096 → 1.029 |
| 32768 × 8 | 1.461% | 1.447–1.483% | 1.170 → 1.052 |
| 32768 × 16 | 0.825% | 0.813–0.829% | 1.047 → 1.012 |

All 18 matched epochs lowered the proxy. Total mean-rank work stayed equal but about 99.6% of ordered positions changed bins in each stage (medians). This is not an equal-update control: the training trajectory and prefix at a wall cutoff can differ. Decision: do not promote this knob as a standalone GPU run. Even the most favorable observed aggregate reduction was under 1.5% of this attention-only proxy, and the existing frozen comparison has priority. Revisit only if device traces implicate rank stragglers.

Reproduce outside source exports: `python -IB /path/to/check.py /path/to/frozen/fasttag/train.py /data`. Results JSON is research metadata only. No H100, optimizer, judge or BPB.
