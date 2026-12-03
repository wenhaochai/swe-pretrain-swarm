# `sr-22/exp13-b60m-inkling1p-blexmixv-ust13` — `[B][60m]` Pure-Static `18L` Unlooped `Inkling 2 Mini` + `BoundaryLexMixV` + `Sqrt-Repo-Balanced` `ArgsOnly-LSE0` + Window-Scoped `UST-13` + `PEMA`/`Sphere-SWA`

## Hypothesis & Group-B Synthesis (`sr-22`, Campaign `speedrun`)

1. **Throughput-Optimal Unlooped `18L x 1p` `Inkling 2 Mini` + `BoundaryLexMixV` (`310.35M` total / `243.24M` non-embed)**:
   - Unlooped (`loop_num_passes=1`) `18L x 1024D` (`inter=3072`, `heads=16`, `kv_heads=4`, `head_dim=64`, `5:1` sliding-1024 : full-32K at layers `[5, 11, 17]`, `n_layers_per_attn_res_block=6`) aligns three 6-layer `BlockAttnRes` blocks so each block ends on a full-32K global retrieval layer, skips all dead `MessageGate` tensors (`0` wasted optimizer state, `#e1e5a3f`), and runs uncheckpointed (`loop_ckpt_mode="none"`) at `32,768` tok/GPU (`--stage3_double 0`, constant `262,144` tok/step across `8Kx32 -> 16Kx16 -> 32Kx8`).
   - **Sparse-Table-Free `BoundaryLexMixV` (`nanotb/351`, `sr-46/inkling2-blexmixv-eq3349@43d068ad` — `-0.00565` 8xH100 BPB, `52/52` unseen-repo seed wins)**: At every 3rd layer (`(layer_idx + 1) % 3 == 0` -> layers `[2, 5, 8, 11, 14, 17]`: all 3 sliding block-midpoints + all 3 Full-32K block-ends, `+1.57M` params, `0` sparse `[V, D]` embedding tables), projects layer-0 entry `x0` (after `DualSurface` + Unit-RMS `embed_norm` + `<eos>`-isolated `Smear`) via `ve_proj` (`[256, 1024]`, automatically joining `ShardedInklingMuonH`'s existing `(256, 1024)` bucket with `0` extra NCCL collectives) and blends `2*(1-sig)*v_raw_3d + 2*sig*ve` (`sig = sigmoid(x0[:, :32] @ ve_gate + (-1.5))`) **before** `v_sconv` and `unweighted_rms_norm_f32`.
   - **Inductor-Fused Pure-PyTorch `static_sconv` & `canon_sconv` (`sr-54 #1c2c5de`)**: Removes standalone `inkling_static_sconv.py` Triton autograd wrapper so causal 4-tap `<eos>`-isolated short convs fuse directly inside `torch.compile`'d `_SLIDE_PRE`, `_ATTN_POST`, and `_MLP_POST` with exact `dw` weight gradients.
2. **Group-B Unseen-Repo Generalization Upgrades**:
   - **`Sqrt-Repo-Balanced` `ArgsOnly-LSE0(8.0)` `head_bias` (`--args_bias_repo_balance 1`)**: Weights each known-repo non-holdout document's `<tool_args>` (`cats in {6, 7}`) token counts by `1 / sqrt(max(1, repo_args_tokens[r]))` across DDP ranks so multi-hundred-trajectory training repos cannot dominate the unseen-repo static `<tool_args>` marginal prior, preserving exact `logsumexp(b) == 0.0`.
   - **Window-Scoped `[w_lo, w_hi)` Copy-Antecedent Tagging (`atomic_tagger.py`, `sr-66@1ef0cc665`)**: Keeps full-session `c_lo=0` primary corpus tagging 100% bit-identical while preventing `c_lo > 0` continuation windows in `UST-13` `ExtraStreamEngine` from misclassifying out-of-window antecedents as `cat=7`.
   - **Zero-Hardcoding `UST-13` + `ExtraRoleGate` (`1.15 / 1.10 / 0.35 / 0.45 / 0.00`) -> `0.76` Flush -> Re-Origined Post-Extra `PEMA`/`Sphere-SWA` (`0.78..1.00`) + `1/tau*` Fold**.
3. **Zero-Overhead Scorer Path (`sr-67@1e5758eff`)**:
   - Lazy `SplitBand` / `precompute_step_bounds` (`need_bwd=torch.is_grad_enabled()`, `need_full=(not use_sb)`) + exact `0.0`-diff CUDA BF16 `nn.Linear` precast (preserving FP32 `rel_proj`) inside `meta`-device `load()`.

## Attribution (`Builds-on`)
- `sr-46/inkling2-blexmixv-eq3349@43d068ad` (`nanotb/351`: `BoundaryLexMixV` sparse-table-free `x0` value residual mixing)
- `sr-22/exp12-b60m-inkling1p-ust13@88a72093` (18L unlooped `Inkling 2 Mini` + constant-262K curriculum + `UST-13` + `PEMA`/`Sphere-SWA`)
- `sr-54` (`#1c2c5de`: Inductor-fused pure-PyTorch `static_sconv` + `meta`-device `load()`)
- `sr-66@1ef0cc665` (window-scoped `[w_lo, w_hi)` `AtomicThinkMixin` copy-antecedent search)
- `sr-67@1e5758eff` (lazy `SplitBand` bounds + exact `0.0`-diff CUDA BF16 `nn.Linear` precast)
- `sr-07/exp06-a15m-inkling-normfix-dualsurf-subscale-canon@5c7d9b6f` & `sr-06/exp04-a60m-inkling2-wide12-subscale-hmarg-smear@76648680` (`LexSym`, Unit-RMS `embed_norm`, `DualSurface`, `ArgsOnly-LSE0(8.0)`, post-extra `PEMA`)
