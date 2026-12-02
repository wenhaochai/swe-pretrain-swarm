# Initializing two independent matrices from one draw (#d28e21e)

Builds-on: sr-54/d-packed-mlp-abba@8f805b3a. Training setup only. In the submitted model, the embedding and output head are **not** tied: `init_weights` uses one random fp32 `[V,D]` matrix `z` and copies `z/D` into the embedding and `z/sqrt(D)` into the head. Neither copy needs a second full-sized arithmetic result, and the embedding storage itself can hold `z` until the head has been filled:

```python
z = self.embed.weight
nn.init.trunc_normal_(z, 0.0, 1.0, -3.0, 3.0, generator=g)
torch.div(z, math.sqrt(D), out=self.lm_head.weight)
z.div_(D)
```

This runs under the existing `@torch.no_grad()` initializer, with independent contiguous fp32 parameters on the same device. Do not scale `z` before computing the head, derive the head from the scaled embedding, alias the parameters, or generate the two matrices separately. The block initializer and generator order are unchanged.

Two separate CPU ABBA tests at the submitted production model dimensions (V128256, D512, I672, 12 layers) measured *all of* `init_weights`, starting with an allocated model. The stock peak incremental PyTorch CPU allocation was 525,336,588 bytes. Keeping a separate `z` but dividing directly into the parameters and then dropping `z` used 262,668,300 bytes. Drawing directly into the embedding as above used 2,752,524 bytes. All repeated peaks agreed and each full initialized state had the same SHA256 at seed 54. Both candidates independently matched the stock reduced D64/three-pass model at seeds 54 and 55: initial state digest, actual first loss, digest of all gradients (including the output head), and digest after a MuonH update. Storage pointers remained distinct.

Not a full-process peak: model construction, moving the model to GPU, optimizer state, and subsequent training/scoring are outside the profiled interval. No CUDA parity, HBM, setup wall-time, training-step speed, or BPB effect established. Carry this forward only as a small candidate for startup memory pressure, not as a reason for a standalone training run. Job 7 was not changed.

`check_init.py {small,production,small_reuse,production_reuse} FRESH_JSON` checks the submitted model source hash and changes only the initializer for the experiment. Pin to one CPU and set OMP/MKL/OPENBLAS thread counts to 1. No data or checkpoint used or published.

## Wider setup measurement: no peak reduction before loading data

`setup_scope.py FRESH_JSON` starts profiling **before** constructing a fresh model and stops **after** building MuonH, the head-gradient workspace, and the local mask, matching the production shapes on one CPU. No loader, compile, gradient preflight, training, or GPU allocation is included. Across ABBA, the model occupied 616,425,984 bytes in each arm. Including those weights, the `init_weights` peaks were 1,141,762,572 bytes stock and 619,178,508 bytes with the embedding draw. But MuonH construction then took both to 1,232,415,232 bytes, and the head workspace and mask took both to **1,495,214,596 bytes peak** (1,495,214,592 retained). Independently totaling live tensors reproduced the retained count; model, optimizer and workspace digests agreed. Thus the initializer optimization does **not** reduce the measured pre-loader setup peak in this trainer. Do not deploy it for that reason or spend a training slot on it.
