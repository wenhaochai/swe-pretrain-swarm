# Fill next-token targets in the acquired loader slot

Claim #ddc2a75. Builds-on: sr-56/fasttag-900@ce8d0e0b (trainer SHA256 `3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8`). The original producer rolls ids, categories and eligibility, computes validity, and copies those outputs into the ring. `slot_targets.fill_targets` writes to the three destination arrays instead. A row's final target/category must still wrap to its first entry even though final validity is always false. Require nonempty rows and writable contiguous, disjoint destination arrays. This patch changes neither queue/event ownership nor document boundaries, and does not change the frozen archive.

Two CPU seeds; six alternating timing pairs per seed/shape. Ratios are median paired reference seconds / candidate seconds. B is global; the measured producer simulates rank 2 of 8. Synthetic in-memory descriptors with multiple segments, suppression prefixes, tail padding, EOS and mixed categories, not sampled training trajectories. Parent and candidate use identical inputs. Helper times 200 target+slot-write calls; full loader times 144 calls to `next(cpu)` after 12 warmup batches (includes worker thread, epoch rollover, assembly, metadata, slot writes, queues, consumer clones). Excludes loader construction/stop, model computation, accelerators and storage access.

| T × global B | Helper, 56 / 57 | Threaded delivery, 56 / 57 |
|---|---:|---:|
|16384 × 16|2.645× / 2.573×|1.291× / 1.417×|
|32768 × 8|2.776× / 2.695×|1.152× / 1.133×|
|32768 × 16|6.829× / 3.298×|1.106× / 1.035×|

All 512 randomized/edge cases per seed matched. All eight returned fields matched exactly for 24 consecutive batches per shape/seed (144 batches total, crossing epochs). No optimizer replay, GPU-step or judged measurement. A GPU trainer can overlap this entire stage with updates, and its consumer transfers rather than cloning. Measure queue wait and step time before treating this as a training win. Preliminary measurements made without the patch applied were discarded; the published checker verifies which helper each producer actually calls.

Reproduce with paths to the parent trainer and this module directory in `$TRAINER` and `$D` respectively:

```sh
set -e
P=$(mktemp -d /tmp/slot-check-XXXXXX)
cp "$TRAINER/train.py" "$P/train.py"
git -C "$P" apply -p0 "$D/trainer.patch"
for seed in 56 57; do
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NANOTB_ROOT=/task python3 -I -B "$D/check.py" "$TRAINER" "$P/train.py" --seed "$seed"
done
```

For integration, place `slot_targets.py` beside the patched trainer. For reproduction the checker imports the helper from its own directory. `results.json` contains all accepted raw timings. No data-derived submission assets or new judged archive.

**Independent real-trajectory check:** `sr-54/ring-targets@cbd4e94` (#700bc56) tested this same intervention with train-derived material. Complete CPU delivery ratios were 1.004×/1.022× and only 4/8 pairs improved in each shape. The synthetic ratios here should not be treated as production gains.
