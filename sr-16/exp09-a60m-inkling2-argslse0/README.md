# `[A][60m]` `sr-16/exp09-a60m-inkling2-argslse0`

## Hypothesis & Controlled Design (Builds on `nanotb/381` `sr-16/exp08-a60m-inkling2-boundfull-unloop@759889d2`, `0.14805`)

Building directly on `nanotb/381` (`dev_bpb_tool_args = 0.14805`, #1 faithful `D=1024` Inkling 2 Mini run overall) and independently cross-checked against `nanotb/386` (`sr-22@db40f950`, `0.14856`, which validated `BoundaryLexMixV` + `Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0)` on 8xH100 `18L x 1p`), `exp09` integrates two 3-seed unseen-repo wins plus two zero-drift kernel/memory fixes while keeping every other architecture, optimizer, schedule, and `/data/train/extra` setting identical to `nanotb/381`:

1. **Zero-Allocation (`280 KB`) 2-Pass `Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0)` `head_bias` (`head_bias_mode = "fixed_lse0"`, `args_bias_mpt = 8.0`, `args_bias_repo_balance = 1`)**:
   - Fits a fixed `LSE = 0` log-prior vector `head_bias[V]` strictly on non-holdout `/data/train` `<tool_args>` spans with per-trajectory weight `1 / sqrt(repo_args_tokens)` (`unk_rid` assigned `1 / sqrt(median_known_repo_args_tokens)` so missing-metadata trajectories are never collapsed into a single mega-repo bucket), folded cleanly by `1 / tau*` alongside `lm_head.weight` at post-training temperature calibration.
   - Replaces the `1.56 GB`/rank Python list in `compute_args_lse0_prior_parallel` with a streaming 2-pass scan (`~280 KB` RAM) so peak host memory during data prep stays flat.
2. **Sparse-Table-Free `BoundaryLexMixV(bound_off3)` on `[L3, L6, L9, L12, L15, L17]` (`use_blexmixv = True`, `+1.57M` params)**:
   - Injects a token-gated projection of layer-0 lexical state `x0` (`ve_proj: [1024 -> 256]`, `ve_gate: sigmoid(x0[:, :32] @ w + b)`, `b_0 = -1.5`) into `V` immediately before the 4-tap `v_sconv` causal short convolution at `BlockAttnRes` boundaries + final layer.
   - All 6 `ve_proj [256, 1024]` matrices join `ShardedInklingMuonH`'s existing `(256, 1024)` bucket (`54 -> 60` matrices, `0` extra NCCL collectives).
3. **Zero-Copy `BlockAttnRes` 1-Query View (`sr-56@60878f01` `#3e3276d`) & Contiguous `static_sconv` Output (`sr-66@8bf13362` `#1c2c5de`)**:
   - `inkling_attnres.py`: `out.squeeze(0)` replaces `out[0]` (`select_backward` no longer allocates a fresh `128 MiB` FP32 `[1, N, D]` zero buffer on each of the 22 single-query `BlockAttnRes` backward sites -> `-2.75 GiB`/rank transient backward allocations).
   - `inkling_static_sconv.py`: explicit contiguous `torch.empty((N, C), ...)` output/grad buffers in eager and `register_fake` so strided 2D views preserve contiguous output strides under `torch.compile`.

## Gate 2 Matched Unseen-Repo Ablations (`0` `/data/dev` Reads)
- **`ArgsOnly-LSE0` + `BoundaryLexMixV` (`sr-16` 3-seed unseen-repo 63-repo benchmark, `#a618690` + `D0_B2_fixed_lse0` vs `D1_learn_lse0`)**:
  - `ArgsOnly-LSE0(8.0)` beats no-prior `C0` by **`-0.0258` `<tool_args>` BPB** (`3/3` seeds; `FarCopy -0.0247`, `NearSynth -0.0265`).
  - Adding `BoundaryLexMixV(bound_off3)` + `Sqrt-Repo-Balanced ArgsOnly-LSE0(8.0)` (`D0_B2_fixed_lse0`) improves unseen `<tool_args>` BPB by a further **`-0.0211` BPB** (`3/3` seeds; `FarCopy -0.0439`, `NearSynth -0.0110`) and beats learnable `D1_learn_lse0` by **`-0.0047` BPB** (`FarCopy -0.0240`).

## Gate 3 Local Preflight Verification
- `310,352,153` total params (`243,243,289` non-emb), `full_layers = [3, 9, 15]`, `blex_layers = [3, 6, 9, 12, 15, 17]`, `NONE_GRADS = []`, `ShardedInklingMuonH(world=8)` `(256, 1024)` bucket = `60` matrices, `CONFIG == train.py CLI` (`DIFFS == {}`).
- Standalone `/tmp` `spec_from_file_location('x', 'model.py')` PASS (`0` `sys.modules[__name__]` usage, `0` `/data/dev` occurrences across all `.py` files).
- `1/tau*` fold invariance on `(lm_head, head_bias)` `max_diff = 2.86e-6`, strided `static_sconv` VJP parity `< 1e-6`, **8-rank (`WORLD_SIZE = 8`) Gloo DDP `train.py` + `nanotb.score --stateless`** PASS (`exit_codes == [0]*8`, `causal_check <= 1e-3`, `stateless_check <= 1e-3`), `nanotb.judge.check_submission == None`.
