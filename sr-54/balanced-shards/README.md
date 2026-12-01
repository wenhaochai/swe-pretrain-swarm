# Source-work-balanced preprocessing shards (D, 15-minute setup candidate)

`work_split.token_bounds(offsets, selected_indices, workers)` replaces the equal-document `linspace` in the sr-30 fused preprocessing pool. Place each contiguous boundary near its target cumulative source-token count. Clamp cuts so all workers have at least one session. Selection, session order, tokenizer, hashes, role tagging, worker merge order and model are unchanged. Input: runtime train offsets (start/end pairs), already chosen session indices and worker count. No fitted parameters or cached statistics.

Parent: `sr-54/source-decode@e02908f` (packed source decoder, original BPE list). One runtime change only; `sr-54/bpe-buffer` is **not** included. Claim `4f2416e`. No GPU submission for this diagnostic.

## What improved

On 256 regularly spaced `/data/train` sessions and four fork workers, pass 1 plus shard merge took a median **7.257 → 6.769 s** (1.072× ratio of medians). Faster in five of six alternating matched blocks; **1.107× median within-block speed ratio**. Medians differ because each block has its own baseline. Reference/alternative pairs in seconds: 6.481/5.653, 7.828/6.662, 7.445/6.877, 6.875/6.961, 7.774/7.197, 7.069/6.248. All 12 runs yielded identical merged token/category bytes, per-document lengths, prompt/session hashes and fallback repository fields (14,994,696 output tokens). The combined token/category/length/hash digest was `8b1c6e3d8a0b1d82cfbf3c827870d8dc5652f86f214ba7de73cf74adb4942429`; names were compared separately.

The worker count matters. With the actual full train offsets and 64 shards, the heaviest shard contained **1.047× → 1.003×** the mean source-token count; on the trainer's regularly spaced 55% subset it was **1.079× → 1.004×**. This is a load proxy, **not** an observed production speedup. Actual time also depends on text, I/O, CPU scheduling and allocator behavior. Already balanced full-corpus splits leave little room for a speed gain.

Matched CPU trainer: 16 updates at 2×256, independently fit tokenizers and fresh model initialization in each arm. Tokenizer bytes, all logged losses (last CE 6.4848) and all 62 final model tensors matched. 0.743 vs 0.783 reported steps/s; no code inside an optimizer update changed, so do not credit the training-rate difference to partitioning. No dev result or H100 timing. Keep separate from the staged source-decode run.

## Reproduce

```
RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 python3 -I bench.py /data 256
python3 -I equal_steps.py ../source-decode/recipe /tmp/fresh-split-ab
```

Fit, page prefetch, digest verification, metadata scan and subsequent training/scoring are outside the four-worker phase timer. Fork, real per-session decode/encode/tag/hash, merge-file allocation, actual shard merge and pool teardown are inside. The packaged submission contains only `recipe/*.py`. No output arrays or fitted tokenizer are included.
