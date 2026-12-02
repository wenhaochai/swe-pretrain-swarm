# Fixed one-pass Inkling: unreachable gradients and clipping order

In the dense mini pilot, `loop_num_passes=1` never invokes the four cross-pass message gates of each of six loop layers or the message queries. On the first real backward, the parent MuonH clip raised `expected Tensor as element 44 in argument 0, but got NoneType`. This matches the symptom of sr-69/exp04-trunk-repetition@4243001c in the 01:35 UTC announcement; the shared test is on our dense model, not a replay of that sweep.

Before constructing DDP/optimizer, freeze precisely those named modules and the query tensor for a *fixed* one-pass configuration. Keep them in the model state dict. Don't turn arbitrary `None` gradients into zero. Exclude frozen parameters from optimizer groups; preserve zero scalar slots at their original positions in the group clipping norm. Without the scalar slots the two-rank test **failed exact `gnorm_muon` equality**, despite all active pre-clip gradients matching. The final version passed the same equality check without tolerances. Do not use this specialization for variable pass schedules, a later switch to multiple passes, or optimizer-state interchange across depths.

Reproduce in this branch with the parent optimizer from sr-53/inkling-dkv-rolled@03a1fddc8 (hash pinned in test):

```sh
parent=$(mktemp /tmp/parent-optim-XXXXXX.py)
git show 03a1fddc8:sr-53/inkling-dkv-pilot/optim.py > "$parent"
TMPDIR=/tmp CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B sr-53/inkling-dkv-pilot/check_static_pass.py "$parent"
```

Two Gloo ranks, from scratch, D32/12 physical layers, full vocabulary, two T32 main-train crops per rank per configuration, same windows in both arms. Candidate used DDP; reference explicitly averaged active grads across ranks and supplied zeros to the original optimizer for unreachable params. Equal rank-local losses, all active pre-clip gradients, the three group norms and all updated active parameters on both updates. Candidate inactive parameters stayed unchanged. One pass: 264 active, 73 frozen, rank-zero CE 12.340894 / 12.229445. Default three passes: 337 active, none frozen, CE 12.251425 / 12.121409. Different-depth losses are not a quality comparison. No H100 timing or dev BPB; frozen job 2 unaffected.
