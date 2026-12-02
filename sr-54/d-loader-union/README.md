# Exact sparse-embedding row union (#5186e5a)

`reduce_grads` needs **one ascending union over all ranks' input windows**, not just the local slice. The parent loader widens every uint32 window to int64, stacks the local windows, then concatenates the widened global windows for `np.unique`. `BatchRows.prepare` marks a reusable `vocab`-byte bitmap directly from uint32 views. It writes only the local windows into an owned int64 array and enumerates the marked indices in ascending order. Every call clears the bitmap; each producer thread needs its own instance. The bitmap is not trained or carried into scoring. This is an isolated diagnostic; the parent `job/` and queued and staged training archives are unchanged.

For B=8, T=32768, V=128256, the baseline materializes 2 MiB of widened windows plus a 2 MiB concatenation before `np.unique`; the candidate reuses 128,256 bitmap bytes. Both return the local int64 tensor and global int64 row list. These are sizes of specific arrays, not a measured peak or total memory-traffic estimate. NumPy indexing and `unique` may use internal temporaries.

## Checks

- `test_loader.py`: **64/64** synthetic rank/step comparisons matched the unmodified threaded loader on flattened int64 inputs, document boundaries, maximum document length, and sorted global row IDs. Includes wraparound, a nonzero start, a discarded suffix and local batch size two. This tests batch contents, not thread throughput or GPU collectives.
- `bench_rows.py`: also checks eight rank slices over four synthetic batches per shape/distribution, non-contiguous and repeated inputs, unsigned ID bounds and previous-result ownership. No train or dev text was used. In timed cycles the arms consume exactly the same already-resident windows. The head/tail case puts 90% of draws modulo 512; it is not a fitted traffic model.
- `cpu_results.json`: original 12 cycles per case, elapsed time only. `check_results.py` reconstructed all six median paired A/B ratios. For B=8,V=128256 uniform the individual four-call cycle ratios ranged from 16.39 to 1422.99. **Do not use these highly variable elapsed-time numbers to forecast training speed.**

`thread_results.json`: separate four-cycle run, same seeds and CPU affinity, with `time.thread_time_ns` alongside the elapsed timer. All 24 cycles favored the bitmap on thread CPU time. Ratios below are medians of the within-cycle A/B, not divisions of marginal medians. Even within the same run the elapsed and thread ratios differ materially.

| Global B | V | Synthetic draws | Stock thread ms | Bitmap thread ms | Paired thread A/B | Paired elapsed A/B |
|---:|---:|---|---:|---:|---:|---:|
|8|128256|uniform|97.425|1.555|64.96|215.76|
|8|128256|head/tail|15.519|1.436|10.55|35.57|
|16|128256|uniform|228.848|2.967|75.88|120.69|
|16|128256|head/tail|41.069|2.986|13.71|7.37|
|8|32768|uniform|41.348|1.431|27.57|123.32|
|8|32768|head/tail|14.633|1.547|9.71|8.45|

Reproduce with single-threaded libraries, on one available CPU:

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# Run from this experiment directory (source, not an extracted archive).
taskset -c 3 python3 -IB test_loader.py
taskset -c 2 python3 -IB bench_rows.py --cycles 4 --json /new/path/thread_results.json
python3 -IB check_results.py cpu_results.json thread_results.json
```

The benchmark excludes window selection, mmap faults, document-boundary construction, pinning, the prefetch queue, H2D and training. The live loader queues four batches on a background thread. A preparation win can save zero exposed step time if that queue stays populated. A later hardware comparison should time dequeue stalls and end-to-end steps at unchanged batch/optimizer/scoring settings before integrating this helper.

## Does the consumer actually wait? (synthetic CPU follow-up)

`bench_queue.py` keeps the reference four-batch queue, puts the producer on CPU 2 and the consumer on CPU 3, and uses one simulated rank (3/8), B=8, T=8192, V=128256. The reference runs its original `_run`; the candidate constructs the same queued tuple with the bitmap. Both operate on the same synthetic in-memory array, including EOS markers, with pinning disabled. All four tuple fields matched across **24 sequential batches** before timing. For each requested sleep duration, independent runs in ABBA then BAAB order started at the same input step, discarded four warmups and timed 16 dequeues. Values below are medians of the four run means for each arm.

| Requested consumer sleep | Stock get ms | Bitmap get ms | Stock total ms/item | Bitmap total ms/item |
|---:|---:|---:|---:|---:|
| None | 178.183 | 9.138 | 178.188 | 9.903 |
| 80 ms/item | 71.720 | 0.049 | 169.272 | 88.031 |

At 80 ms requested sleep the bitmap consumer almost never waited appreciably **on average** (each run mean <0.054 ms), whereas stock mean waits ranged from 3.51 to 96.20 ms. Elapsed sleep can exceed its requested duration; these total times are not just requested sleep plus measured wait. This shows that some preparation time can be hidden by prefetch, not how many milliseconds would be exposed in the real trainer. No eight-rank contention, mmap faults, pinning, GPU compute, H2D or scoring. Run `taskset -c 2,3 python3 -IB bench_queue.py /new/path/queue_results.json` with the thread limits above. `check_queue.py queue_results.json` checks trace completeness and prints absolute differences separately for the two run orders.
