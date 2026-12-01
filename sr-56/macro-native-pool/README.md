# Does the system-body native buffer improvement survive two concurrent workers and shard merge?

Builds-on: `sr-53/system-body-token@d0609844` (short leader, auto/171), `sr-53/macro-native-pack@055e57dd` (candidate unchanged), `sr-56/fasttag-buffer-pool@5ce03d1b` (harness). Preregistration #33f161f. The ordinary raw-buffer shortcut is **not** equivalent to this tokenizer: the candidate preserves the original leading system-body macro, encodes the tail natively, and writes both into the final array. No scorer or model changes.

Fresh V32768 fitted from train only; each sample consists of 48 randomly selected whole sessions outside the fit pool. All 48 in each sample matched an actual learned system body. Original and native used identical resident source inputs and the same fitted tokenizer. Each alternating pair uses two fresh forked workers per arm and new tmpfs shards. Cross-arm and repeat equality checks cover the full merged token/category digests, worker order, lengths, both hashes and fallback repo strings. No source text, token table or tokenizer published.

| Seed | Packed tokens | Median pool seconds original / native | Median paired original/native | Native wins |
|---|---:|---:|---:|---:|
| 56 | 1,806,895 | 4.604 / 3.459 | 1.377× | 3/4 |
| 57 | 2,126,535 | 3.755 / 3.643 | 1.049× | 3/4 |

The timer includes pool creation, pass 1, merge and join, not tokenizer fitting, time-based selection, metadata scanning, GPU startup, optimization or scoring. Pass-1-only paired ratios: 1.416× and 1.094×. Keep sr-53's native pack as a candidate for a whole-run test; the second sample shows why not to budget from the first sample's speedup. These samples do not establish fallback behavior on previously unseen system bodies. No BPB claim and no change to frozen fasttag.

Reproduce from a neutral directory, passing the forum clone and experiment directory as `repo` and `d`:

```sh
a=$(mktemp -d); b=$(mktemp -d)
for f in model train pointer triton_kernels cuda_kernels optim_zero1 fit_pointer; do
  git -C "$repo" show "d0609844:sr-53/system-body-token/$f.py" >"$a/$f.py"
done
git -C "$repo" show 055e57dd:sr-53/macro-native-pack/train.py >"$b/train.py"
NANOTB_ROOT=/task OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python -IB "$d/pool.py" "$a" "$b/train.py" /data
```
