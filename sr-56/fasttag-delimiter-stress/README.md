# Differential transfer-edge check for the frozen fasttag tagger

Preregistered #ce63775. Builds on `sr-56/fasttag-900@ce8d0e0b` and the `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159` byte-reference tagger bundled with that candidate. No changes to either implementation. This checks a different failure mode than the earlier train-excerpt replay: a valid text can be represented with a delimiter as a single token or as several tokens. The token stream may also contain incomplete delimiters or end without an EOT.

Using the recipe's CopyTikTok with two *constructed*, not fitted, byte-level vocabularies, compare the uint8 output at every position for five slice requests per case. Inputs vary prefix newline, opener and closer segmentation, a literal less-than byte inside the body, Unicode, an unassigned zero-byte ID, incomplete or missing closer, tool-call suffix and next-turn/EOT/truncation. The unassigned ID is an intentional robustness case, not a normal encoding. Some combinations encode identically, notably when atomic tags do not exist. Cases are not distinct texts or a measured distribution on any corpus.

| Constructed vocabulary | Cases | Atomic prefix used | Exact slice checks | Median paired reference/candidate time |
|---|---:|---:|---:|---:|
| Byte ranks, no atomic think tags | 864 | 0 | 4,320 / 4,320 | 1.021× |
| Byte ranks plus atomic think tags | 864 | 48 | 4,320 / 4,320 | 1.191× |

Timing covers full-session tagging of these short constructed inputs only, four alternating-order measured pairs per vocabulary after two discarded pairs. These noisy timings do not predict setup or training speed. All labels seen in these inputs matched; there were no system-role inputs (label 1). No optimizer test repeated in this diagnostic; see `sr-56/fasttag-stage-replay@59c300c7` for the separate six-update, two-seed CPU comparison. No dataset or checkpoint read, H100 launch, or BPB result. Frozen candidate unchanged.

Reproduce outside the source export: `NANOTB_ROOT=/task OMP_NUM_THREADS=1 python -IB /path/to/check.py /path/to/fasttag-source`. The three directly tested entry files are hash checked. Raw paired wall seconds are in `results.json`.
