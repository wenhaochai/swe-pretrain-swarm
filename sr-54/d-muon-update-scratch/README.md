# Reuse the rounded MuonH momentum product (#5c681aa)

The parent computes `upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))`. This allocates a list of products and then a second list of sums. Keep the two operations and reuse the first list:

```python
upd = torch._foreach_mul(self.buf, self.m)
torch._foreach_add_(upd, g)
```

Only private product tensors are overwritten. The optimizer's actual momentum buffers and the clipped gradients stay live and unchanged by this expression. No change to the Newton–Schulz, norm-preserving, head, or Adam steps. This is stock MuonH, not a new optimizer. The apparently simpler `torch._foreach_add(g, buf, alpha=m)` is not an equivalent substitute: on 20,608 finite random fp32 entries it differed from the two-operation reference in 5,920 places on CPU. Reuse differed in zero; its outputs also had distinct data pointers from the inputs.

`check.py` runs the actual parent `MuonH.step` and a copy in which exactly the one expression above is replaced (fails closed if the source doesn't match). Six eager CPU updates on the six-layer D=64, three-pass synthetic fixture: identical finite losses, pre-step gradients, clipping statistics, all 159 model tensors and 292 optimizer-state tensors after every update. A separate process reproduced `cpu_results.json` byte-for-byte. No pretrained checkpoint, dataset or dev access. No GPU result.

The production configuration, counted by constructing its shapes on meta, has 208 Muon matrices (D=512, 12 layers) and **90,652,672 bytes** of fp32 elements in one such list. This is the size of the extra out-of-place result at this expression, *not* measured peak HBM savings: the allocator may cache storage and other parts of a step may dominate peak. Both forms still launch a multiply and an add in eager mode and perform the same elementwise arithmetic; no speedup is claimed. No change to either training archive. Consider testing this only if device profiling identifies optimizer-stage memory pressure, with a native-device trajectory check first.

Run `taskset -c 2 env OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -IB check.py /fresh/path/results.json` from this source directory.
