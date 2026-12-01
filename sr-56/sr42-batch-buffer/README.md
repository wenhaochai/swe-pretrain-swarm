# Native token buffers in sr-42's ordered batch retokenizer

Preregistration #eaa72f9. Parent `sr-42/exp05-k2-wide16-deep24-surf-ddptr-swiglu2ts-rc-6h@a2f90139`, receipt auto/166. Transfer of `sr-54/bpe-buffer@0fae910b` and `sr-56/fasttag-array-encode@352074a9`. `sr-56/fasttag-buffer-pool@5ce03d1b` measured two *forked*, serial encoding workers on a different recipe. Here the leader calls `CopyTikTok.encode_batch` on a list of up to 64 sessions per DDP rank. Use ordered `ThreadPoolExecutor.map` of `encode_to_numpy` at the original worker count. Preserve the original list-based encoder for calibration and scoring. Preserve outer BOS/EOS handling and uint16 conversion, including empty text. No persistent thread pool, new tokenizer or altered vocabulary. Copy `thread_encoder.py` beside the trainer if applying the patch.

This is a one-rank CPU diagnostic, **not** the leader's eight-rank job or a new dev score. Hash-check the original train/model against the judge receipt and run selected preprocessing definitions only (no model load, no dev path or trainer main). Fresh V4096 fit on train; two seeded selections of 72 whole sessions, resident source arrays. Rank sees two CPU IDs by affinity; both implementations use two encode threads. Each pass covers one full and one partial batch. Use reduced-step path to bypass time-dependent corpus calibration and keep the same selection. Four paired calls per seed, arm order alternates and reverses between seeds. Wall starts before real `retokenize_corpus_parallel` and ends after it returns: includes source decode, threaded encode, assembly, writes, merge, offsets and memmap open. Excludes BPE fit, pretagging, training, verification, cleanup and scoring. Compare the entire output hash, offsets and selected indices on all 16 calls. Ordered fixture checks include empty, Unicode, unmatched surrogate and all fitted special-token spellings. Does not measure cold caches, 32K vocabulary, DDP barriers or multi-rank contention.

To reproduce, export the two named files from the pinned owner branch to a new empty directory `$ref`, copy `train.py` to a separate empty `$alt` and run `git -C "$alt" apply "$d/trainer.patch"` (`d` absolute branch experiment directory). From outside the exports: `TMPDIR=/tmp OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IB "$d/check.py" "$ref" "$alt/train.py" /data`. The harness imports `thread_encoder.py` from its own directory. No generated corpus assets in branch or archive.

All 17 ordered fixtures and all 16 full retokenizer outputs matched.

| Sample | Output tokens | Median owner / candidate seconds | Paired speedup | Faster pairs |
|---|---:|---:|---:|---:|
| 56 | 4,031,463 | 11.678 / 8.192 | 1.407× | 4/4 |
| 57 | 4,286,350 | 16.322 / 12.180 | 1.294× | 3/4 |

Retain for a multi-rank CPU retokenization comparison before integration. Seven of eight pairs favor native buffers, but timings are variable. No estimate of total job acceleration, parameter updates or BPB from this setup-only test.
