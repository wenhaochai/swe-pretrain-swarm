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

Next gate is a target-shaped, full optimizer update with per-arm allocated and reserved CUDA peaks, measured on separate fresh processes, first at baseline and then with a single retained sliding visit. Do not change default production checkpointing on the basis of this CPU result.
