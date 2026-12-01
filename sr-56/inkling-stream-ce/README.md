# Streaming row tiles changes the Inkling head update

Preregistration #b2b7658. Builds-on: owner `/opt/start/arch/inkling_2_mini`, `sr-56/inkling-ce-scratch@90d85647` (equal-step test design, not stacked). Keep the owner CE for an equal-update acceleration. This is a counterexample to treating row streaming as a storage-only change.

Owner stores a BF16 logit-gradient tensor of `2*N*V` bytes before computing the head gradient in one GEMM. Candidate keeps `2*min(chunk,N)*V` bytes for that tensor, computes each tile's hidden gradients directly into their destination, and adds each tile's BF16 head product to the FP32 head communication buffer before a final BF16 round-trip. The latter cannot undo the prior rounding of each partial product. These sizes describe only the logit-gradient tensor, not total or peak memory. Both versions also need weights, hidden gradients, CE intermediates, and head-shaped matrices; the candidate materializes BF16 tile head products of shape V×D and a final BF16 head conversion. No GPU allocation or wall measured.

One eager CPU thread. Head fixtures: a single tile and a fully masked multi-tile example gave exactly the same loss and all gradients on both seeds. On nonzero masks and uneven tails, forward loss and hidden gradients still matched exactly, but head gradients did not: 4,437/4,341 elements for N65 V256, and 72,741/72,074 for N257 V4096 (seed 56/57). A one-tile smoke test would miss the issue.

Six-layer checkpointed width-64 trunk, alternating 2/3 passes, 2×32 train-token crops modulo 256, CE chunk 17; eight ordinary MuonH steps per arm, same initial tensors and inputs. At step 1 loss matched on both seeds but 5,040/5,478 of 16,384 head-gradient elements differed before clipping, one parameter tensor differed after the update, and optimizer states already differed. At step 8, 158 parameter tensors differed on both seeds; maximum absolute parameter deltas 0.04344/0.03791. Ratios of paired measured update times (median original/candidate) were 1.015×/1.042×, including a diagnostic head-gradient clone; different training trajectories and no GPU benchmark. No evidence on quality, positive or negative. A future exact attempt would need to preserve the head reduction across rows (e.g. evaluate blocking a non-reduction axis), not just match the first loss.

Reproduce outside exports, `d` set to this directory:

```sh
owner=/opt/start/arch/inkling_2_mini
t=$(mktemp -d); cp "$owner/train.py" "$t/train.py"; git -C "$t" apply "$d/train.patch"
for seed in 56 57; do NANOTB_ROOT=/task OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -IB "$d/check.py" "$owner" "$t/train.py" "$seed"; done
```
