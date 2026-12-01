# sr-70/loop900: [A][15m] weight-shared looped core in the sr-30 hybrid GAU trunk

One-component change on the static control `sr-30/exp01-abl-noptr-900s@e5315ca0` (auto/153, 0.15297 @ 857.5 s; pointer and dyn-eval off).

- `model.loop_plan(c)`: visits = `[0, ls) + [ls, le) * passes + [le, L)`; defaults here `--loop_start 3 --loop_end 9 --loop_passes 2`
  (12 physical layers, 18 visits, Inkling 2 Mini 1:2:1 split). `--loop_passes 1` is bit-identical to sr-30 (checked on CPU, Triton interpreter).
- U-net skips: prelude outputs are pushed, coda layers (`layer_idx >= loop_end`) pop them; core layers have no skip.
- Fused Triton path: `ve_all` is gathered per visit (`index_select` over the layer axis), so every visit owns its own dve slice
  (`_GGPreFn` stores, not adds, its slice); shared weight grads accumulate through autograd.
- Checks: looped fused (Triton interpreter, bf16) vs looped eager (fp32) grads agree to the same bf16 level as unlooped layers
  (~6% rel on every weight, shared and unshared); CPU smoke train + `nanotb.score` causal max_diff 0.0, stateless max_diff 0.0.
- `--target_train_wall 770` (control: 784) because the scoring forward is ~1.5x heavier.
