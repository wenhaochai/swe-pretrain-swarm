# Stop the warmup producer after the two batches actually consumed

[D] Claim #2e08b39. Builds-on: owner `inkling_2_mini/train.py` SHA256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`. The daemon thread in `Loader.__init__` runs an infinite producer loop. The stock trainer consumes two batches for warmup, restores weights, then creates a second loader at the training cursor. Replacing the variable does not stop the first thread: once its depth-four queue fills, its producer cannot enqueue another batch, and the thread retains its loader. This experiment bounds that **first producer only**. Do not replace the training loader.

```python
from warm_loader import finite_warm_loader
WarmLoader = finite_warm_loader(Loader, M.doc_boundaries, steps=2)
# Only the constructor immediately before warmup:
loader = WarmLoader(train_toks, T, B, rank, world, data_seed=42 + args.seed)
# After warmup, keep the original Loader(..., start_step=step).
```

Use only when the warmup consumes exactly `steps` batches. A third read on a two-batch loader would block. The reference's permutation, global embedding row selection, local boundaries and pinned payload are unchanged. If adapting another loader variant, bound its own assembly loop instead of reverting it to this stock implementation. No effect on scoring or checkpoint format.

**Measured resource outcome, not a speedup.** On both seeds the stock warmup thread was still live with four queued batches after draining two and allowing the producer to fill its queue. It had called `window` 112 times (seven global batches started); the candidate called it 32 times, exited, and left zero queued tensors. In the old queue alone the tensor payload was 2,573,584 / 2,590,292 bytes per simulated rank. This excludes producer locals, the in-flight batch, allocator overhead and consumer references. The CPU check disables tensor pinning; **not a pinned-memory, peak-RSS or aggregate eight-rank measurement**. The stock producer was explicitly released after each measurement only for test cleanup.

| Seed | Unpaced warm-to-first-training-batch wall, median paired ref/candidate | Exactness |
|---|---:|---|
|56|0.953×|two warmup and eight restarted updates matched|
|57|0.995×|two warmup and eight restarted updates matched|

Timing: six alternating pairs with no simulated compute and no saturation wait, from constructing the warm loader through the first batch from the distinct training loader. Warm-to-training handoff copies references to the two consumed batches for later untimed verification. Both loaders use the real train memmap at T32768, global B16, simulated rank 3/8. Timing excludes model/optimizer, CUDA/pinning, saturation diagnostics, data digests and thread cleanup. No evidence for a faster handoff. The separate reduced real-train replay uses T32, two zero-LR warmup updates, an explicit reset of both model and optimizer, then eight ordinary MuonH updates with an unchanged fresh loader in both arms. Hashes of all 10 consumed batch payloads, all losses and all final parameters matched per seed. No H100 job or dev result.

Run `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NANOTB_ROOT=/task python3 -I -B check.py /opt/start/arch/inkling_2_mini --seed SEED` separately for 56 and 57. `results.json` includes per-pair seconds, saturated queue diagnostics and ten-loss traces. Use this as a bounded-lifetime fix for trainers with this two-loader pattern, not a reason to alter the frozen short-run control.
