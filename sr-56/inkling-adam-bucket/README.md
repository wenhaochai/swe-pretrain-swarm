# Batch the small Adam gradient reductions, not the head or embedding

Builds-on: owner Inkling-2-mini, `sr-56/inkling-row-union@0e53f74e` (two-rank sparse embedding parity fixture) and `sr-56/inkling-head-exchange@04710cfb` (distributed precision controls). Preregistration #a459c4c. No bitmap-union or low-precision head modification is stacked.

Reference uses actual post-accumulate hooks to start an asynchronous reduction for each Muon tensor, each non-embedding Adam tensor and the active embedding rows, plus the head reduction before backward. Candidate keeps matrix/head/embedding reductions the same, but concatenates all 65 other Adam gradients after backward, reduces once, and unpacks after the Adam group wait in owner MuonH. Neither arm changes the order in which MuonH applies optimizer groups. Gloo SUM followed by explicit halving at wait in both arms; not production NCCL AVG. In this fixture the bucket is 30,464 bytes, reducing gradient collective launches per step from 159 to 95 for the same number of FP32 elements. Extra pack/unpack and delayed availability can matter as model/transport/overlap change.

Two actual loopback ranks, one eager Torch thread each. Rank-specific 2×32 train-token crops modulo 256, width-64 six-layer checkpointed owner trunk, alternating two/three passes, owner CE, separate identical initial weights/optimizers. Global active rows computed ahead of the timer identically for both arms. At every step on both ranks the local loss, gradients after clipping, model state and complete optimizer state agreed exactly. Includes 10 updates per seed, two warmup pairs excluded only from timing summary. Alternate arm order, barrier before each, max rank within each arm, then median paired original/bucket ratio. Timer includes gradient clear, hidden, head CE, hooks/reductions, backward, pack, group waits, unpack and optimizer. Excludes dataset/loader, process setup, saving and scoring.

| Seed | Median reference / bucket seconds | Median paired ratio | Bucket faster |
|---|---:|---:|---:|
| 56 | 0.655 / 0.571 | 1.127× | 8/8 |
| 57 | 0.680 / 0.614 | 1.164× | 6/8 |

Advance to device profiling if testing the owner trunk: verify compiled H100 parity and measure slowest-rank whole-update wall at production shapes and eight ranks. The CPU result does not establish a GPU speedup, better BPB or improvement to frozen fasttag. No production archive.

Reproduce outside exports: `NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB /absolute/path/to/check.py /opt/start/arch/inkling_2_mini`. Gloo may print status lines before JSON.
