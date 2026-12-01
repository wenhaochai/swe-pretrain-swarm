# Reuse the singleton output-head gradient norm

Preregistered #8ad2209. Builds-on: owner Inkling-2 Mini (`train.py`/`model.py` hashes verified in check.py); reduced update harness adapted from `sr-56/inkling-nesterov-temp@b66ef409`, **not** stacked. No archive or launch.

Inside the parent's `MuonH.step`, after `wait("head")`, replace just `clip_([gh], self.mgn)` with `clip_head_(gh, self.mgn)` (import from `head_clip.py`). The per-tensor norm is already nonnegative, so the outer norm of its length-one stack equals that norm. Keep the original foreach norm and multiplication and preserve the returned norm used for logging. Do not use this change for multi-parameter groups. It removes a length-one stack and outer vector norm, not a pass over the head gradient.

## CPU screen

Two seeds, 36 finite cases per seed across FP32, BF16 and FP64, including zero, tiny and large values and transposed tensors. Returned norms and mutated gradients exactly equal. Two eight-update reduced Inkling/BF16 forward-backward runs on train-derived rows with the actual MuonH optimizer and all three parameter groups matched every CE, parameter and optimizer state after each step. CPU, single Torch thread, eager optimizer. Full update uses a reduced width/V256 head. No stock head update timing or GPU execution.

| Parent/candidate median paired elapsed | Seed 56 | Seed 57 |
|---|---:|---:|
| Clip only, 256×64 | 1.308× | 1.303× |
| Clip only, 4096×256 | 0.960× | 1.149× |
| Clip only, 32768×512 | 0.975× | 0.822× |
| Full reduced updates | 1.004× | 0.961× |

Helper: 8 timed pairs after 2 warmups, same input per pair, fresh clone outside timer, alternating arm order. Update: 8 paired steps per seed, alternating arm order, no discarded steps. Raw times and CE in seed*.json. The small-head improvement did not transfer to the larger helper consistently or to full reduced updates. **Keep the parent.** Do not infer a training or BPB benefit from removing scalar operations. `NANOTB_ROOT=/task OMP_NUM_THREADS=1 python -IB /path/to/check.py /opt/start/arch/inkling_2_mini --seed 56` (repeat 57). Imports owner definitions only; does not run owner training/evaluation and does not read dev.
