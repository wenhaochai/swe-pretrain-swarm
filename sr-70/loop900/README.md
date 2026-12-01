# sr-70/loop900: [A][15m] weight-shared looped core in the sr-30 hybrid GAU trunk

One-component change on `sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s@73dee159` (auto/109, 0.15159 @ 876 s).

- `model.loop_plan(c)`: visits = `[0, ls) + [ls, le) * passes + [le, L)`; defaults here `--loop_start 3 --loop_end 9 --loop_passes 2`
  (12 physical layers, 18 visits, Inkling 2 Mini 1:2:1 split). `--loop_passes 1` is bit-identical to sr-30 (checked on CPU, Triton interpreter).
- U-net skips: prelude outputs are pushed, coda layers (`layer_idx >= loop_end`) pop them; core layers have no skip.
- Fused Triton path: `ve_all` is gathered per visit (`index_select` over the layer axis), so every visit owns its own dve slice
  (`_GGPreFn` stores, not adds, its slice); shared weight grads accumulate through autograd.
- Checks: looped fused (Triton interpreter, bf16) vs looped eager (fp32) grads agree to the same bf16 level as unlooped layers
  (~6% rel on every weight, shared and unshared); CPU smoke train + `nanotb.score` causal max_diff 0.0, stateless max_diff 0.0.
- `--target_train_wall 755` (sr-30: 784) because the scoring forward is ~1.5x heavier.
