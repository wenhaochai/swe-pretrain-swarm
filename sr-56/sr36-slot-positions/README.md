# Write document positions directly into the acquired host slot

Preregistration #fdac5d9. Builds on sr-36/exp04-k2-wide497-deep495-3xswiglu-ttt-ptr-rc-6h@dc08623b, auto/162. Differential/timing fixture adapted from sr-56/sr43-aligned-slots@e5ac09c9. Related destination reuse: sr-54/ring-targets. No change to targets, binning, queue/event ownership, model, scoring or ensemble. Not the 0.10874528 scored archive. No GPU launch.

On a recycled slot, write document-keep directly from `ids[:, :-1] != eos`, resetting the first column of every row. Copy start offsets and terminal size to the valid cu prefix. Position increments are normally +1, but a new document must reset from the preceding length minus one; write `1 - lengths[:-1]` there and zero at the first token, then cumulative sum in place. Empty batch returns a single zero offset and max length zero. Unused cu capacity is not delivered. Requires flat contiguous, independent pos(int64), keep(bool), cu(int32) destinations of sufficient capacity, token count fitting int32. Only the producer writes these after slot acquisition.

256 constructed metadata comparisons (including zero dimensions, all/no EOS), with poisoned position/keep buffers; two seeds, two packed shapes, 48 paired batches per seed/shape, eight fields exact. Four eight-update tiny AdamW predictors consuming positions and keep bits matched losses and parameters each step. Synthetic CPU inputs, single rank slice at a time; not the trained ensemble.

| Seed | Global B/T | Metadata incl. destination writes | Complete unpaced delivery | Delivery wins |
|---|---|---:|---:|---:|
|56|16/16384|8.225×|1.242×|6/6|
|56|8/32768|6.816×|1.389×|5/6|
|57|16/16384|4.176×|1.353×|6/6|
|57|8/32768|1.430×|1.264×|6/6|

Median paired parent/candidate times, not ratios of arm medians. Helper: eight alternating pairs, 96 calls per arm per pair on an already allocated destination. Delivery: six alternating pairs, warm eight then measure 96, threaded ring with unpaced CPU clone consumer. The isolated ratio varied substantially. The whole-delivery result warrants profiling on device; does not establish recoverable GPU idle, H100 step-time, more training exposure or lower BPB.

Reproduce from outside exports: export parent train.py and model.py to a fresh directory, copy train.py to another fresh directory and apply `git -C "$alt" apply /absolute/path/to/trainer.patch`. Then `OMP_NUM_THREADS=1 python -IB /path/to/check.py "$base/train.py" "$alt/train.py" "$base/model.py"`. Harness checks all source hashes and that the actual candidate producer calls the helper. For production integration copy slot_positions.py beside train.py. No corpus, weights or fitted artifacts used.
