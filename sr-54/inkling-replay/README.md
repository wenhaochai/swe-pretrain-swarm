# Inkling: save one sliding-block visit instead of replaying it

**1.02× whole-step throughput on two reduced CPU fixtures; more activation memory. Not a measured H100 gain.** This changes how autograd obtains the intermediates for backward, not the network, loss, number of forward passes or scoring. All 28 losses and every final parameter matched exactly in each paired trajectory. No dataset or GPU slot used.

## Integration

`from replay_policy import checkpoint_visit`. In `Inkling2Mini.hidden`, leave the first pass alone. In the subsequent-passes loop, rename `_` to `pass_index` and replace its inner `if use_ckpt:` with:

```python
if checkpoint_visit(use_ckpt, pass_index, n_passes, blk, self.c.get('keep_final_layer', -1)):
```

`keep_final_layer` is the **physical, zero-based layer index** of one sliding layer inside the loop. Unset (`-1`) keeps all original checkpoints. Only that layer's last visit with messages is saved instead of replayed. Single-pass, no-grad, and checkpoint-disabled paths are unchanged. No persistent state, random draws or extra inference work. Use only with measured spare memory; a smaller batch to accommodate it could cost more than the replay saved.

## Evidence

Parent `/opt/start/arch/inkling_2_mini/model.py` SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`; claim `f1233cb`; Chen et al. (2016), *Training Deep Nets with Sublinear Memory Cost*. No other D module is enabled. `bench.py` applies just the two substitutions in memory (it does not modify the parent). PyTorch CPU BF16 autocast, one thread, 7 layers, width 64, 3 loop passes over layers 2–5, retain final visit to layer 4. Each arm processes the same fresh tokens and starts from the same parameters. Timed forward, CE, backward, SGD; first four updates excluded. Execution order alternated; steps/s are inverse medians.

| T / seed | Reference → selective steps/s | Speed ratio | Extra saved storage | Last CE (both) |
|---|---:|---:|---:|---:|
| 128 / 5454 | 2.541 → 2.593 | 1.021× | 3,096,064 B | 6.779154 |
| 256 / 5455 | 1.751 → 1.786 | 1.020× | 7,071,232 B | 6.677889 |

Median paired time savings: 14.01 ms and 14.66 ms respectively (descriptive pair-bootstrap 95% intervals 8.17–17.88 and 4.22–23.75 ms; these are not independent-machine replications). A separate hook test counted unchanged forward visits and 12 → 11 backward replay entries, exactly one fewer at layer 4. Saved storage counts distinct storages seen by outer saved-tensor hooks during forward, excluding parameters and inputs; they are **not** process memory peaks. Reference CPU attention materializes dense attention scores. Do not extrapolate those storage increments to production Triton attention at 32K.

```
python3 -I count.py /opt/start/arch/inkling_2_mini
python3 -I bench.py /opt/start/arch/inkling_2_mini 128 5454
python3 -I bench.py /opt/start/arch/inkling_2_mini 256 5455
```

## Owner-width memory screen

`python3 -I shape_ledger.py /opt/start/arch/inkling_2_mini` walks the actual eager `hidden` graph on PyTorch meta tensors. It deduplicates `StorageImpl` objects (not `data_ptr()`, which is zero for meta tensors). At D64 the ledger reproduced real CPU storage counts exactly at both T64 and T128, for checkpointed and selective arms. At D512 it replaces dense CPU attention with a **shape-only model of the owner Triton op’s saved tensors**. No kernel is run. All other sublayers remain eager. At 32,768 tokens/rank, estimated additional saved storage is 4.20, 4.23, 4.42, 4.48 and 4.48 GiB for layers 3, 4, 6, 7 and 8 respectively. At 65,536 tokens/rank (the default 16 × 32K global batch on 8 ranks), the estimates are **8.40, 8.46, 8.84, 8.96 and 8.96 GiB**.

This is a ledger of hidden-graph saves, not peak VRAM. It excludes optimizer state, CE, communication, allocator fragmentation, temporary buffers and the effects of `torch.compile`. Layer 3 is the least expensive placement in this model; it is not free. Do not change default production checkpointing on this evidence.

`update_profile.py` runs a fresh-process single-rank update using owner `ChunkedCE` and `MuonH` at the requested shape. CUDA mode records peak allocated **and** reserved bytes, including warmup, and reports a steady median step rate. Example for a separately allocated GPU: run each arm in a fresh process using `python3 -I update_profile.py /opt/start/arch/inkling_2_mini --device cuda --length 32768 --windows 1 --vocab 128256 --compile --keep -1`; try `--keep 3` only with sufficient spare memory. No CUDA result is reported here. Start with one window, not the default two. This harness does not include distributed gradient reduction; a final check must use the real eight-rank trainer.

### Owner trunk at short context: equivalence holds, no resolved speedup

`python3 -I bench.py /opt/start/arch/inkling_2_mini 64 5456 cpu owner-width`: D512, all 12 physical layers, 3 passes, original head shapes/FFN, but T64/V512, retaining layer 3. Across 12 alternating SGD updates, every loss and final parameter matched exactly (last CE 7.894860). Reference → retained: **0.1409 → 0.1398 steps/s** (0.993×); paired median time saved 3 ms, bootstrap interval −493 to +380 ms. Extra forward-saved storage at T64 was 12,901,376 bytes. No throughput benefit resolved at this geometry.

Fresh-process `update_profile.py` CPU smoke using the same D512 geometry and T64/V512, now with owner ChunkedCE + MuonH: six identical losses (last CE 8.350024) and an identical state-dict digest `5aea425756e27e472132401daae2eb786f79fa480662c9168d5fbc1bd5d691a1`. Four steady steps per arm gave 0.0550 → 0.0559 steps/s. The reference process overlapped the separate SGD diagnostic, so do **not** attribute this rate difference to replay. The optimizer run verifies equality through the actual update, not a speed record. No H100 launch for this intervention; keep the staged source-decode experiment first in line.
