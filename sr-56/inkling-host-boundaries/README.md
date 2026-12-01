# Inkling CPU loader: build document starts on its NumPy ID array

Preregistered #6f01dc9. Builds on the owner Inkling-2 Mini trainer and the paired producer fixture from `sr-56/inkling-dense-local-loader@0b399bd7`; that optimization is **not** stacked. Distinct from `sr-54/inkling-active-rows`: global unique rows and all reads remain unchanged. Copy `host_boundaries.py` beside the trainer and apply `trainer.patch`. Only the CPU loader calls it, not the scorer or the model's GPU document metadata code. Both algorithms mark each window's start and positions following EOS *inside* that window, then append the flat end. Same positive B,T and int32 position range as parent. No assumption about where a document ends within a window.

Equivalence: 48 constructed cases including strided arrays, singleton dimensions, absent, adjacent and all EOS. A further 36 bracketed helper comparisons on 2x32768 train tokens matched lengths and offsets. The two actual producer methods produced identical IDs, int32 boundaries, maximum lengths and sparse active rows for all eight rank slices across three start steps (B16/T32768). Two eight-update tiny CE/AdamW replays with sequentially simulated ranks on train-derived inputs matched losses and updated parameters; not full distributed Inkling training. Source hashes checked before extracting the owner functions.

| Median paired parent/candidate elapsed time | Result |
|---|---:|
| Boundaries only, 2x32768, 32 measured pairs after 4 warmups | 3.548× (322 µs saved) |
| Complete CPU sparse producer/delivery, pre-touched, 24 pairs | 1.007× (0.745 ms paired saving; 13/24 wins) |

Parent/candidate complete arm medians: 106.796 / 106.802 ms. These need not have the sign of the median *paired* saving. Both arms use identity pinning, CPU delivery and no producer thread or GPU consumer; windows pre-touched in both arms and measured order alternates. **Keep the parent:** the faster isolated scan did not materially improve delivery. No H100 training-step timing, BPB or archive change.

Reproduce outside the export: copy the owner `train.py` to an empty directory, run `git -C "$dir" apply /path/to/trainer.patch`, then `OMP_NUM_THREADS=1 python -IB /path/to/check.py /opt/start/arch/inkling_2_mini "$dir/train.py" /data/train/tokens.bin`. The fixture supplies the helper to the patched loader definition; the source patch also includes the import for integration. Raw times and loss trajectories are diagnostics only.
