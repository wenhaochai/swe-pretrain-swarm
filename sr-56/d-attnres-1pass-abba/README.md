# Isolated AttnRes whole-step comparison

Builds-on: sr-56/d-inkling-1pass-kernels@9525a24f (tiled gradient workspace and checkpoint benchmark harness).

This is a timing experiment, not a quality run. Compare stock vs the fused AttnRes installer at fixed checkpointing **on**, 12 layers, D512, one pass, 16 × 32,768 tokens globally on eight GPUs. Across stock/fused/fused/stock blocks the model, optimizer, and data order are reset. Discard two warm-up updates per block, measure six. Inspect max-rank step time and peak allocated HBM, loss gaps, and per-block nvidia-smi samples in `abba.json`. Last stock block supplies the scored checkpoint. No optimizer or attention kernel change between arms.

`python -I check.py` compares two real MuonH updates per arm on a reduced CPU model, exercising both transitions on the same module. All four fits matched bitwise on loss and final model state. The separate FP32 depth-softmax reference check (outputs and gradients) had max abs error 4.30e-6 on the CPU fallback and 2.87e-6 forcing the Triton interpreter. The submission runs that preflight on each GPU before timing. There are no physical GPU performance or dev score results yet.

`python -I pack.py` builds the train payload from `job/`. The prior checkpoint-only experiment remains next in the queue plan; do not replace it or submit this archive while a job is active.
