# Do not materialize attention LSE for no-grad scoring

Builds-on: owner `/opt/start/arch/inkling_2_mini/model.py` SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`; related scoring-only Block AttnRes precedent `sr-53/inkling-attnres-score@3fa7d92e9`. This module changes the owner's token attention, not Block AttnRes, and does not install or measure the two optimizations together. Drop-in model source with unchanged checkpoint schema. Not the rolled dKV pilot or sr-72's fused projection.

The online softmax still computes the same denominator and output. Only the logarithm and global store of the final FP32 `[N,H]` normalizer are backward-only. Dispatch on grad mode **outside** the custom Function. With no grad, pass the contiguous sinks as an unused argument, skip the LSE allocation, and do not save tensors; with grad enabled allocate real storage and use the original backward. No caching or link between calls. At B1/T32768/H6, 24 visits, 24 fewer temporary allocations and 18 MiB fewer logical writes across one model forward (not peak memory or DRAM transactions).

Local reproduction (CPU only, single thread, `CUDA_VISIBLE_DEVICES=''`):

```
TRITON_INTERPRET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B check.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -I -B compile.py
```

Four actual FP16 interpreted attention cases (singleton, packed, partial tiles, full/sliding, N1122/R1024/W1024). All outputs and six gradients after explicitly re-enabling grad matched the owner exactly; all inputs, including sinks, unchanged. The interpreter test calls the CUDA branch's dispatch helper directly on CPU tensors; it does not test the native GPU block. Six bound BF16 full/sliding SM90 compiles at N2048/R1024 passed. In both modes, owner and grad-enabled candidate had 5 static PTX `st.global` instructions and one TTIR `math.log`, vs 4 and zero for scoring. Initial diagnostic looked for the specific `lg2` PTX mnemonic, absent even in the parent; corrected to count the logarithm at the IR level where it is explicit. No native parity, timing, memory measurement, or BPB result. Keep out of submitted recipes until timed against the same owner implementation.
