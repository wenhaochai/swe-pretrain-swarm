# Limit the lifetime of MuonH's Nesterov directions to one shape group

Builds-on: `sr-53/inkling-dkv-rolled@03a1fddc8`; `nesterov.py` byte-identical to `sr-56/inkling-nesterov-temp@b66ef409`; see also `sr-54/inkling-nesterov@57664fb2`. Prior work reused the scaled-momentum temporary instead of allocating a second full list. This change applies that helper **inside** the existing shape-group loop. Momentum and clipping still run globally; gradients can remain DDP bucket views. Do not write into them to build directions. For the current group, construct disposable directions, stack in the original orientation, and drop the list before stacking parameters and entering Newton–Schulz. No change to writeback, head, Adam, losses or serialized state. Optimizer only, no score policy or persistent cache. Original trainer not modified; put these two modules next to the pilot's train.py and replace its optimizer import with `from optim_group import MuonH` in a fresh trial.

On the actual D512 matrix shapes (208 matrices in 8 groups), all FP32 direction buffers together take 90,652,672 bytes; largest group's directions take 49,545,216 bytes. These counts exclude the contiguous update stack, inputs, previous iteration's tensors and backend scratch. Not a claim about overall trainer memory. Going from two global foreach ops to two per group might cost GPU dispatch time.

Two Gloo ranks, D32, three passes, T32, full vocab, 6 optimizer updates on real main-train crops. After each update, both rank losses, all model weights, every parameter gradient, clipping norms and the complete saved optimizer state matched the parent exactly. Verified the source matrix gradients were bucket views; loaded a separate copy of the parent optimizer's state into the candidate halfway through. Synthetic stock-shape memory experiment uses independent fresh processes, alternating order. It stops after consuming each group's oriented stack: excludes Newton–Schulz, writeback, AdamH/Adam, model forward/backward. Reports process high-water RSS growth after input allocation, not isolated allocator size. No native or judge result.

```
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 GLOO_SOCKET_IFNAME=lo
python -I -B -m torch.distributed.run --rdzv-backend=static --master-addr=127.0.0.1 --master-port=29653 --nproc-per-node=2 check.py
for arm in parent global group group global parent; do python -I -B peak.py "$arm"; done
```

Observed first/reverse process pair (KiB incremental high-water RSS; seconds for isolated phase): parent 177920/177920, 0.1663/0.1683; disposable global list 144072/143968, 0.1029/0.1085; group-local 98188/98192, 0.0883/0.0945. Group-local reduced this phase's RSS growth by about 45 MiB beyond the prior global helper. Do not read these as full-step times or total memory savings.
