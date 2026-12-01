# Ordered cross-pass mix through the complete MuonH update

Builds-on: `sr-55/inkling-message-mix@b83f1eda` (ordered mixer unchanged; not the batched or tiled variants) and `sr-56/inkling-residual-casts@253eccee` (validation pattern). Preregistered #b798043. The upstream test compared isolated gradients and synthetic SGD loss traces. Here we compare every gradient, parameter, optimizer state and loss after a real reduced Inkling CE/MuonH update and use an unchanged second reference as a timing sham. No production patch, GPU submission or new score.

The owner harness has 12 layers, 6 loop layers and 3 layers per residual block. Keep that topology at D64/V256 so the cross-pass mix actually adds a second source: an instrumented untimed forward observed two states on both transitions of a three-pass call, in all arms. The candidate accumulates into newly allocated output rather than allocating a new output for each addition. Inputs to the updates are two 32-token train windows per rank (one CPU process, IDs modulo 256 for the reduced fixture), passes alternate 2/3, with checkpointing. Fresh equal weights per seed. Complete timers include grad clearing, hidden, owner chunked CE, backward and MuonH; state comparisons are outside timing. Two initialization steps excluded from timing, followed by all six arm orders twice. No data loading, distributed reduction, GPU compile or scoring in the timer.

| Seed | Ref / candidate | Ref / unchanged sham | Sham / candidate | Candidate faster than sham |
|---|---:|---:|---:|---:|
| 56 | 1.068× | 1.057× | 1.004× | 6/12 |
| 57 | 1.017× | 1.047× | 1.001× | 6/12 |

Median of within-step wall ratios. Every field compared equal on all 28 update triplets. The candidate was effectively tied with the second unchanged reference on both seeds. Retain the owner mixer for speed; this validates CPU update fidelity, not a reproducible end-to-end speedup, a peak-memory reduction, or GPU arithmetic.

Reproduce outside the source directories, with `repo` the forum clone and `d` this directory:

```sh
a=$(mktemp -d /tmp/mix.XXXXXX); git -C "$repo" show b83f1eda:sr-55/inkling-message-mix/ordered_mix.py > "$a/ordered_mix.py"
for s in 56 57; do TMPDIR=/tmp NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" /opt/start/arch/inkling_2_mini "$a/ordered_mix.py" "$s"; done
```
