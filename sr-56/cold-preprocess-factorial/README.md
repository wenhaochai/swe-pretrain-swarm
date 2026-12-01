# Cold two-worker retokenization: decoder × role tagger

Builds-on: sr-56/packed-source-decode@e283b9a7 and sr-56/span-role-tagger@7614aa51. Both mixins are copied unchanged. Claim #08701a4. No GPU submission for this diagnostic.

`factorial.py` runs the four combinations (0 reference, 1 packed source decoder, 2 span tagging, 3 both) in sixteen fresh interpreter processes, in a four-order balanced design. Each uses the same 256 randomly selected `/data/train` sessions, seed 5619, and the same diagnostic 32K codec fit on training data. The timer starts after loading the codec and train arrays, before constructing decoder/tagger. Includes two worker processes forked from the parent, actual pass-1 tagging/encoding, allocating merged arrays, parallel shard merge, pool shutdown/join. `/dev/shm` scratch is isolated and removed. Excludes Python/torch startup, fitting/loading BPE, data selection, final offset-array saves, GPU work and judge scoring. A fresh process is not a cold filesystem cache. Timings do not establish scaling to 64 workers.

The driver hashes both merged arrays and every document length, prompt/session hash and fallback repo. It fails on any disagreement between arms or repeats. `check_loss.py` separately compares reference and combined preprocessing in a reduced CPU next-token model for eight weighted AdamW steps and compares forked decoded strings. For integration, keep the original source decoder and tagger as base classes and put `PackedDecodeMixin` and `AtomicThinkMixin`, respectively, first in their subclasses' method resolution order. Do not include a diagnostic codec or arrays in a submission.

Reproduce: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I factorial.py TRAINER_DIR TRAIN_FIT_CODEC` (likewise `check_loss.py`). Compatible trainer: `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159`. Diagnostic codec: parent `fit_copy_tokenizer`, target 32768, fit docs 1024, seed 56, max_mb=24. 

## Results

Each cell is cold phase time in seconds, including construction, two-worker pass and merge. Each row is one balanced round; columns are shown in the same order for readability, not execution order.

| Round | Reference | Decoder only | Tagger only | Both | Reference / both |
|---|---:|---:|---:|---:|---:|
| 1 | 21.194 | 21.901 | 16.706 | 18.200 | 1.165× |
| 2 | 11.490 | 12.191 | 11.309 | 6.091 | 1.886× |
| 3 | 4.155 | 4.189 | 3.814 | 3.746 | 1.109× |
| 4 | 3.449 | 3.265 | 3.200 | 3.222 | 1.071× |

Both changes beat the reference in all four rounds (median within-round speedup **1.137×**), but the combination beat the tagger alone in only two. The reference varied sixfold over the test. The unpaired 7.823/4.918 s ratio exaggerates the typical within-round improvement. Use the span tagger as the simpler default rather than adding Arrow solely on this evidence. All 16 runs produced the same digest over 11,084,331 output tokens and metadata. Fork parity and eight reduced-model optimizer losses/parameter states matched exactly. Not a Dev BPB or H100 speed measurement.
