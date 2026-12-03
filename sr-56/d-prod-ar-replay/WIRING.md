# One-pass AttnRes v2 for exp08

Target: `sr-69/exp08-inkling-noloop-60m` at `89eb75f5`. Copy **only** `inkling_attnres_patch.py` and `inkling_attnres_v2.py` alongside its `train.py` and `model.py`. Leave `model.py`, `inkling_attnres.py`, attention, optimizer, and checkpoint loader in place; inference imports exactly the old modules. Do not install the sr-56 reference monkey patch.

## Trainer wiring

In `train.py`, just after the existing optional `M.compile_blocks(); OZ.compile_optim_helpers()` block and **outside** its `if`, before the first GPU preflight, insert on every rank:

```python
undo_ar = None
if device.type == 'cuda' and int(args.loop_passes) == 1:
    from inkling_attnres_patch import install
    undo_ar = install(M, compile_mlps=bool(args.compile))
```

`M` is the trainer's existing `import model as M`. The install covers both `pf_model` and the real model. Pass `False` for eager projections; this flag controls compilation of the *new MLP tail*, not Triton. On the compiler-error retry, after the trainer restores eager globals and sets `args.compile = 0`, immediately **before** `run_peak_gpu_preflight(...)`, add:

```python
if undo_ar is not None:
    undo_ar()
    undo_ar = install(M, compile_mlps=False)
```

This recaptures the eager projection functions as well as disabling the new MLP compile. Leave the existing no-checkpoint / split / whole-block memory retries alone. For an ABBA harness, install after fixing projection functions, and `undo_ar()` between arms. Hold stage/input, checkpoint mode, weights, optimizer state, dropout RNG and warm-up fixed. Do not compare two independently adaptive preflights as if only AttnRes differed.

## Model wiring and checkpoint replay

There is **no on-disk model edit**. `install(M, compile_mlps=True)` wraps only `M.Inkling2Mini.hidden`; `undo()` restores its identity. Eval, no-grad, CPU and effective `num_passes != 1` delegate to the captured stock method; explicit `num_passes` overrides the configured default. Direct `Block.forward` and `split_checkpoint_block` remain stock (the former does not know the effective pass count). Parameters, state-dict keys and saved config are unchanged. The specialized training loop calls the block stages directly; module hooks attached to `Block.__call__` are not dispatched by that path. It is intended for the pinned trainer, not arbitrary customized block classes.

Each physical block executes once. Keep the production 9-item metadata tuple and compute both attention bounds once per `hidden` call. The local pre-stage shares one normalized input for sliding Q/K/V, or produces three independently weighted BF16 inputs for a full block; both feed the captured production projections. `_block_attn` still selects `inkling_attn_fused` with the correct sliding/full bounds. Post-stage runs the existing attention projection/short-convolution and then fused AttnRes + weighted RMSNorm before the prenormalized MLP tail. Final readout uses the same fused primitive. No message gates, second pass, alternate attention kernel or pre-loop restart snapshots.

Only the configured core (`[3, 9)` by default) is checkpointed. Split mode checkpoints the local pre and post separately with **non-reentrant** checkpointing, leaving attention outside so backward does not replay it. Whole-block mode checkpoints the entire local block. No-checkpoint mode runs the same local functions directly. All three capture the same stage implementations and immutable block histories: undoing after forward does not switch replay back to stock.

## Precision, memory and acceptance

- Keep embedding dropout in its original position. For stock FP32 embeddings, RMSNorm emits BF16 directly; for FP16 embeddings, preserve the original intermediate FP16 cast. Completed blocks are normalized and stored in hidden dtype (BF16). At a boundary normalize the **incoming** hidden for history and use only the FP32 attention branch as the MLP residual. Else add the incoming hidden to that branch in FP32. Never downcast the MLP partial to save memory.
- The query scale, partial normalization, depth softmax/mix and second weighted RMSNorm are FP32. Cast once on exit to BF16 for projections, MLP input and CUDA final hidden. Nonlinear MLP ops stay FP32 between BF16 linears; its short convolution returns projection dtype. As in stock, the compiled MLP returns FP32 to its caller; the residual sum and hidden cast stay outside the compiled stage. No second MLP input norm.
- Compared with stock, a fused call need not write and reread the FP32 `[N,D]` AttnRes mix (three such mixes on full attention). At `N=32768`, `D=1024`, that's 128 MiB per mix, not a predicted peak saving. Kernels retain compact row statistics/probabilities and reconstruct the mix in backward. Q/K/V outputs have independent storage; retaining Q through split checkpointing need not keep K/V input allocations alive. Three-query backward uses tiled FP32 contributions (128 MiB target for the state-gradient scratch, **not** for all HBM); one tile-reduction launch writes final input gradients. Per-tile query/norm parameter reductions and returned gradients are additional memory. Long-sequence HBM and time require measurement.
- This is algebraic, **not bitwise CUDA parity**: stock and v2 use different FP32 reduction trees, partial-score scaling order and softmax summation. Query gradients in particular can differ through cancellation; BF16 thresholds, operation contraction, Inductor fusion and cross-layer gradient accumulation can magnify small differences. Test all active parameter and embedding gradients, not only hidden or loss. Unused message parameters should remain unused. Prefer synchronized forward/backward/step timings, peak allocated HBM and a matched update trajectory on the intended device before adopting it. No hardware speedup or memory fit is assumed.

## Interaction with the scoped MLP memory budget

Builds-on: `sr-54/d-inkling-mlp-cut@1ba456e67`. That installer wraps stock `_MLP_POST`; it **does not affect the separate `mlp_tail`** defined inside `install`. For an explicit follow-up, scope the backend at that tail's actual Inductor compilation (including later specializations), not around the Python call that creates the lazy compiled function. Leave the paired AttnRes baseline at its current budget.

`python -IB diagnostics/prenorm_tail.py job/model.py job/inkling_attnres_patch.py` extracts the trusted tail and counts distinct storage saved by AOTAutograd. At `D=1024,I=3072` (BF16 input, FP32 parameter leaves), budget 1.0 → 0.75 reduced noninput saved storage per tail from **1042 → 466 MiB** at S2 and **2066 → 914 MiB** at S3. All graphs retained 3 forward and 6 derivative projection GEMMs, with **zero** replayed forward GEMMs. At S3 this saves 1152 MiB vs 1280 MiB in the stock-MLP AOT study: the missing 128 MiB is the normalized BF16 input, now supplied rather than recomputed within the tail. At reduced N=29 the forward and all five VJPs had zero max absolute difference against eager at both budgets. These are graph storage counts, not live CUDA allocations, peak HBM or update times. Do not sum per-tail counts to infer that S3 fits. No training or archive change.
