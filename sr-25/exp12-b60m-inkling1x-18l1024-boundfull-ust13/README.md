# `sr-25/exp12-b60m-inkling1x-18l1024-boundfull-ust13`

**Group B — Data Efficiency (`sr-25`, `[B][60m]`, `budget.json: {"test_time_adaptation": false}`)**

Unifies the `#1` overall **`18L x 1024D` 1-Pass `Inkling 2 Mini` + Orthonormal `DCT-II Split-Band FA3` (`near = 64, freqs = 32`)** trunk (`nanotb/401`, `0.13250` Dev AgenticBPB) with the full Group B v2.5 **`UST-13` + Frozen `ArgsOnly-LSE0` + Non-`<tool_args>` Label Smoothing (`ls_nonargs = 0.04`) + `--argdense_k 3` + 2-Fold CV `J8` MAP** data/loss stack:

1. **`18L x 1024D` Orthonormal `DCT-II Split-Band FA3` (`near = 64, freqs = 32`) + Boundary-Aligned Full-32K (`off = 3`) + `SublayerScale(2.0, 0.5)` + `indep_head = 1` + Batch-Hoisted `ve_cat`**:
   - Replaces coarse scalar far-band relative biases on `[L3, L9, L15]` Full-32K and sliding layers with exact orthonormal rank-32 `DCT-II` basis projection (`near = 64, freqs = 32`, `1e-6` parity vs reference, ~`496K tok/s` throughput on 8xH100 with `ckpt = 0`).
   - Hoists `ve_cat = torch.cat([ve_e(ids_flat)...], dim=-1)` once per batch outside `blocks`, packs WGMMA `QKVRS` / MLP `[gate, up]` / paired KV `static_sconv` (`contiguous torch.empty`), uses `out.squeeze(0)` in `inkling_attnres.py`, and enforces N1–N6 crash guards (`TMPDIR`/`TORCHINDUCTOR_CACHE_DIR`/`TRITON_CACHE_DIR` forced `=` onto `/tmp`, collective-safe 68 GiB HBM seatbelt, FP32 `rel_proj.weight`).
2. **Group B v2.5 `UST-13` Dynamic `extra/` Discovery + `--argdense_k 3` + Prompt-Dedup + Verbatim `<tool_call>` Anti-Loop (`k >= 3`)**:
   - **Full-trajectory head+tail role profiling + `0.72` UST mapped share** dynamically discovers compatible `extra/` SWE subsets (`0` hardcoded subset/tool/path literals, graceful `--mode final` fallback when `extra/` is absent).
   - **8-rank sharded `build_primary_prompt_fps`** excludes off-policy trajectories colliding with primary `/data/train` user tasks; **verbatim `<tool_call>` anti-loop `k >= 3`** masks stuck agent loops (`cat = 10` -> `0.0` loss) while retaining `<tool_response>` context.
   - **`O(1)` 256-token block prefix sum `--argdense_k 3`** (`one_win_per_sess = 1`, `golden_part_tile = 0`, `ctx_warmup = 1024`, `res0_rel = 0.12 -> 0.08`, `tier_a_frac = 0.80 -> 0.85`) selects the highest-`<tool_args>`-density strided candidate window per session.
3. **Frozen `Sqrt-Repo-Balanced ArgsOnly-LSE0` + Non-`<tool_args>` Label Smoothing (`ls_nonargs = 0.04`, `z_loss = 0.0`) + 2-Fold Repo-Disjoint CV `J8` MAP**:
   - Freezes `logsumexp == 0` centered `1/sqrt(max(256, repo_args_tokens))` `tool_args` unigram `head_bias[V]` with **`z_loss = 0.0`** and **396-CTA SM90 non-`<tool_args>`-only label smoothing (`ls_nonargs = 0.04`, strictly `0.0` on scored `<tool_args>` positions)**.
   - Single-pass 2-fold repo-disjoint CV `J8` MAP `(1/tau*, db*)` Dirichlet-shrinkage calibration strictly gated out-of-sample on both folds against scalar `1/tau*` and `tau = 1.0`.
