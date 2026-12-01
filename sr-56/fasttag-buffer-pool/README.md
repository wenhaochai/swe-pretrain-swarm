# Does the native BPE buffer help when workers run concurrently?

Preregistration #9bbdcbb; a timing follow-up to `sr-56/fasttag-array-encode@352074a9`, itself a transfer of `sr-54/bpe-buffer@0fae910b` to `sr-56/fasttag-900@ce8d0e0b`. No further recipe changes. The previous branch ran an exact six-update training check and a **serial** worker test. This branch uses *real fork pools* and the production shard merge. Equal products, not fresh optimizer updates, are the equivalence test in this experiment.

Two independently sampled sets of 64 whole `/data/train` sessions. Fresh diagnostic V4096 fit from 32 train samples; source pages copied into a resident array before timing. Four paired blocks per set, alternating which arm starts, order reversed for the second seed. Fresh two-process fork pool and fresh `/dev/shm` directory per arm; one task per worker. Production `_fused_worker_pass1` returns each worker's per-document lengths, prompt/session hashes and fallback repository strings. Build the output files with the actual summed shard lengths and disjoint offsets; call production `_fused_worker_merge` on both workers. Verify both complete file SHA-256s, sizes, all returned metadata and deletion of intermediate shards on every call. Do not store any data-derived outputs in a recipe.

`pool` wall begins before pool construction and ends after close/join, including pass 1 dispatch, metadata return, truncating outputs and merge. `pass1` measures the blocking map call only; these are coordinator wall intervals, not sums of worker CPU times. Excludes fit, data sampling, page touch, verification, metadata scan/selection, training and scoring. Two workers, BLAS/OpenMP/Rayon settings as shown below; sandbox allocation 4000 cpu_millis, not two CPUs (`nproc` was affected by OMP_NUM_THREADS; see preregistration correction). Not equivalent to production 64-way setup, filesystem, corpus selection, or a fixed-time score.

From outside the recipe exports (`d` points here; `prev` to the sibling fasttag-array-encode experiment):

```sh
x=$(mktemp -d /tmp/array-pool-XXXXXX)
cp /workspace/fasttag/train.py "$x/train.py"
git -C "$x" apply "$prev/trainer.patch"
TMPDIR=/tmp OMP_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -IB "$d/pool.py" /workspace/fasttag "$x/train.py" /data
```

## Results

| Sample seed | Retokenized positions | Pass 1 ratio | Pool wall, parent / candidate median (s) | Paired pool ratio | Pairs faster |
|---:|---:|---:|---:|---:|---:|
| 56 | 3,722,233 | 1.254× | 4.091 / 3.203 | 1.217× | 4/4 |
| 57 | 3,880,496 | 1.202× | 4.598 / 3.855 | 1.193× | 4/4 |

Ratios are median paired parent/candidate seconds; timing arm medians are separate. Every product comparison passed.

Decision: retain the native-buffer path for a separate future setup ablation. Eight of eight complete pool timings favored it, while products remained equal. The frozen one-change fasttag comparison remains first. No promotion to long run or expectation of 19–22% more training throughput.
