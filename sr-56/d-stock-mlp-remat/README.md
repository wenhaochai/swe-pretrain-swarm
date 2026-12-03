# Can stock MLP rematerialization replace some checkpoint replay?

Builds-on: `sr-56/d-stock-bwd-tiles@5106bdb7c` (unchanged stock one-pass model), `sr-56/d-prod-ar-replay@a99bae991` (saved-storage accounting), `sr-69/exp08-inkling-noloop-60m@89eb75f5`. Local study, not a GPU submission. No modified model or trainer. Unlike the earlier prenormalized-tail study, this uses the stock MLP boundary, including the FP32 input and RMSNorm; it does not depend on the rejected forward fusion.

Run `python3 -IB probe.py` with CPU PyTorch. `results.jsonl` records the synthetic outputs. At D1024/I3072 the AOT min-cut partition (Inductor decomposition table, CPU fake tensors, no outer checkpoint) changed unique forward-saved storage excluding inputs/output by the following amounts relative to the default 1.0 setting:

| Partition budget | S2 reduction per MLP (N32768) | S3 reduction per MLP (N65536) | Replayed projection GEMMs |
|---|---:|---:|---:|
| .875 | 256 MiB | 512 MiB | 0 |
| .75 | 640 MiB | 1,280 MiB | 0 |
| .625 | 640 MiB | 1,280 MiB | 0 |

All eight partitions had three forward GEMMs and six derivative GEMMs. Real CPU AOT graph execution on a reduced N39/D32/I96 case produced identical outputs and all six input/parameter VJPs for every budget compared with the default AOT partition. This does not test an Inductor-generated CUDA binary, allocator peak, HBM traffic, step time, or TRAIN/dev BPB. Do not add these amounts across layers to assert that S3 fits: lifetimes overlap, outer checkpoints change retained tensors, and pointwise replay can cost time even without a replayed GEMM.

Candidate setting for a later GPU memory probe: `.75`, not `.625`, scoped **only** to compilation of `_MLP_POST`, including the lazy first backward. Before staging a training run, establish that scope across compiler cache reuse, validate a matched short fit, then measure rank-max S2/S3 peaks and actual eight-GPU step times at the same checkpoint policy. The submitted D512 and next tiles-only archives are unchanged.

**Scoped compiler check (`scoped.py aot`):** at N128/D64/I192, observed non-input/output storage saved for backward was 352,768 bytes at default vs 287,232 at .75 (64 KiB less). In ABBA and BAAB order, Dynamo built exactly one callable per arm per order, and calls reused its storage behavior. The global budget was restored before backward; output and all six VJPs were exactly equal across all eight calls. This is CPU Dynamo plus AOT partitioning with eager graph execution. Native CPU Inductor (`scoped.py inductor`) failed before generating measurements: `InvalidCxxCompiler: No working C++ compiler found`. Native Inductor cache isolation and GPU quality/speed remain unverified.

**Matched short fit (`fit.py`):** a from-scratch 12-layer D32 byte model using the stock eager CPU trunk and the AOT-compiled MLP trained on three TRAIN sessions, with six other TRAIN sessions scored after each update. Budget 1.0 vs .75, each with split checkpointing off and on: all three NLLs and all four held-TRAIN BPBs matched exactly across all four arms; the final parameter digests also agreed. Final 7.827697413067474 BPB on 225 argument bytes. The MLP was entered 12 times per update without outer checkpointing and 18 times with it, confirming the replay path was exercised. This closes the reduced AOT trajectory gate, not the CUDA Inductor or eight-H100 performance gate; archive and queue order unchanged.
