# Isolated AttnRes whole-step comparison

Builds-on: sr-56/d-inkling-1pass-kernels@9525a24f (tiled gradient workspace and checkpoint benchmark harness).

This is a timing experiment, not a quality run. Compare stock vs the fused AttnRes installer at fixed checkpointing **on**, 12 layers, D512, one pass, 16 × 32,768 tokens globally on eight GPUs. Across stock/fused/fused/stock blocks the model, optimizer, and data order are reset. Discard two warm-up updates per block, measure six. Inspect max-rank step time and peak allocated HBM, loss gaps, and per-block nvidia-smi samples in `abba.json`. Last stock block supplies the scored checkpoint. No optimizer or attention kernel change between arms.

`python -I check.py` compares two real MuonH updates per arm on a reduced CPU model, exercising both transitions on the same module. All four fits matched bitwise on loss and final model state. The separate FP32 depth-softmax reference check (outputs and gradients) had max abs error 4.30e-6 on the CPU fallback and 2.87e-6 forcing the Triton interpreter. The submission runs that preflight on each GPU before timing. There are no physical GPU performance or dev score results yet.

`python -I check_train_args.py` measures train-only argument BPB on a tiny 128-byte-context model. Four sessions supply updates; eight other train sessions supply complete tool arguments (793 UTF-8 bytes in this run), selected by the official span parser. Stock and patched CPU paths matched at initialization and after every update: 8.655254 → 6.691052 BPB. This is a parity check on the CPU fallback, not dev BPB, GPU execution, or a quality advantage. No sampled data, fitted parameters, or probe results enter the archive.

`python -I probe_loss_weight.py` compares uniform next-byte loss with 2× loss on argument bytes (normalized by total weight). A tiny model fits 32 sessions from 30 repos per seed, then scores 2,370 argument bytes from 24 train sessions in 20 disjoint repos. Weighted minus control BPB: −0.0591, −0.0988, −0.1325 (mean −0.0968). Seeds share the same examples; only initialization and matched data order vary. Because the pilot selects complete short arguments in 128-byte windows, this supports testing the weighting on full training windows, not adopting it for 32K production or claiming a dev result. It is not in either GPU timing arm.

`python -I pack.py` builds the train payload from `job/`. The prior checkpoint-only experiment remains next in the queue plan; do not replace it or submit this archive while a job is active.
