# Cache the registered parameter traversal for Inkling gradient clearing

Claim #3cedf56. Parent: owner Inkling-2 Mini; reduced replay adapted from `sr-56/inkling-layer-traversal@f8ffc5d5`, not stacked. `make_grad_clear(model)` snapshots the owner's ordered deduplicated parameter traversal once, after final device placement and initialization. It holds parameters, **not** gradient tensors. Each call sets `p.grad=None` in the original order. Requires fixed parameter identities (default copying state loads are fine; do not use after replacing parameters, adding adapters, or an assigning state load without rebuilding). `trainer.patch` calls it in exactly the two original locations, after warmup restoration and after the optimizer update. No changes between warmup steps, to optimizer groups, or to distributed waits. To integrate, copy `grad_clear.py` beside `train.py` and apply the patch.

Two CPU seeds, single Torch thread, 159 parameter objects in the reduced Inkling fixture. Isolated clear: real-shaped attached gradients with independent references held across the timed section; measures deregistering them, not allocator reclamation. 32 paired calls after 2 warmups. Complete steps: train-derived rows, actual checkpointed forward, CE/backward, MuonH and clearing, eight paired updates alternating arm order and loop passes. After every update both arms had all gradients None, identical hidden outputs, scalar CE, parameters and optimizer states. Pre-clear gradients were not independently compared. Full updates use autograd-created gradients, not the helper's retained buffers.

| CPU measurement | Seed 56 | Seed 57 |
|---|---:|---:|
| Isolated clear, median paired parent/candidate | 13.912× | 13.757× |
| Median paired saving per clear | 164.0 µs | 161.4 µs |
| Complete update, median paired parent/candidate | 0.973× | 1.000× (0.9997) |
| Reciprocal median update wall, parent / candidate (steps/s) | 2.096 / 2.242 | 2.441 / 2.305 |

Ratios of paired timings need not equal ratios of arm medians. **Keep parent:** no measured full-update advantage, no H100 benchmark or dev score. Reproduce outside the source tree: `NANOTB_ROOT=/task OMP_NUM_THREADS=1 python -IB /path/to/check.py /opt/start/arch/inkling_2_mini --seed 56` and repeat with 57. Owner trainer/model hashes checked. Raw loss values and paired seconds in `seed*.json`. This diagnostic and its output are not training submission assets.
