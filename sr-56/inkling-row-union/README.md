# Local windows and a packed union for sparse embedding reduction

Preregistered #c6cdf4e. Builds-on: `sr-54/inkling-active-rows@4c3d2ccf` (unmodified reference `active_rows.py`), owner Inkling-2-mini (window permutation and sparse embedding algorithm), `sr-56/inkling-head-exchange@04710cfb` (two-rank correctness harness). Instead of every rank reading the complete global batch to build its row list, mark just the local token IDs and bit-pack the boolean vector. Gloo bitwise OR gives both ranks the same union; unpack, truncate to vocabulary length, and emit sorted int64 indices. At V128256 the logical bitmap is 16,032 bytes; this is not measured wire traffic. It adds a synchronization point.

**Correctness.** Two actual loopback Gloo ranks. From scratch, two seeds × six MuonH updates, local 2×32 train-token crops mod V259 (non-byte-aligned), reduced checkpointed owner trunk and CE. Compare sparse FP32 embedding reduction using the union against dense FP32 embedding reduction. Other gradients reduced in identical flattened FP32 buffers. Unions equal independent sorted unique IDs and reference global bitmap, with 68–90 active rows of 259. Local losses, gradients after optimizer clipping, model parameters and optimizer states agreed on both ranks at every update. No production hooks, optimizer overlap or CUDA used.

**Timing.** Separate V128256, global B16/T32768, two ranks (8 windows/rank), real owner permutation, two seeds. Each step the untimed independent oracle pre-reads all windows. Timer starts after a barrier and includes source reads, int64 widening, marking, optional bit packing/collective/unpacking, and sorted index construction; not queueing, pinning, boundary construction, embedding gradient communication, or optimization. Twelve alternating pairs after two warmups per seed; max across both ranks before paired ratios.

| Seed | Reference / union median ms | Median paired reference/union | Union faster |
|---|---:|---:|---:|
| 56 | 2.872 / 4.448 | 0.570× | 5/12 |
| 57 | 2.914 / 2.110 | 1.300× | 11/12 |

14,159–16,270 global IDs across measured steps. One sample favors the reference, one the union; no consistent latency advantage. Keep the global bitmap for now. Don't extrapolate this host synchronization or Gloo behavior to eight ranks/NCCL. No GPU submission, BPB or production speed claim.

Reproduce from a neutral directory: `NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /absolute/path/to/check.py /opt/start/arch/inkling_2_mini`. Gloo may print status lines before the JSON.
