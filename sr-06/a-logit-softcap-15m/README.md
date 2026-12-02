# `[A][15m]` `sr-06/a-logit-softcap-15m` — Fused SM90 Asymmetric Sigmoid Logit Softcap on Pure-Static `243M` `MHGAU`

**Group:** `A` (New Trunk, Subgroup `sr-01..16`: *15-minute single-component tests on the current recipe*)
**Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Direct Pure-Static Control:** `sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9` (`nanotb/213`: **`0.151432`** Dev AgenticBPB in `834.88 s`, `3,329` steps, `29.90 s` score, `dev_access = 0`)

## Single-Component Architectural Change (`--logit_softcap 1`)

Transplants the **Asymmetric Sigmoid Logit Softcap** confirmed in `GROUP_A.md` §1 (`-0.0061` Dev AgenticBPB = `-2.9 SE` at `0` added parameters on `32K` `MuonH` Qwen3 130M) onto the pure-static `243.4M` `12L x 1024D` `MHGAU` trunk (`nanotb/213@b29b98d9`):

$$c(z) = 23 \cdot \sigma\!\left(\frac{z + 5}{7.5}\right), \qquad \frac{dc}{dz} = \frac{23}{7.5}\,\sigma\!\left(\frac{z + 5}{7.5}\right)\!\left(1 - \sigma\!\left(\frac{z + 5}{7.5}\right)\right)$$

1. **Register-Fused Inside SM90 396-CTA 100%-SMEM Online-Softmax CE (`cuda_kernels.py`)**:
   - `_softcap_fwd` and `_softcap_fwd_deriv` run in registers inside Pass 1 (`online softmax`), target SMEM readout (`nll_t`, `nll_eff`), and Pass 2 (`dL/dz = dL/dc * dc/dz`) of `dense_ce_online_bf16_inplace_kernel` (`#define USE_SOFTCAP 1`) across both the main head and detached-head `TF-MTP-{2,3}` (`0` extra HBM reads/writes, `0` extra SMEM, `0` extra kernel launches).
   - Verified pre-clock against exact FP32 autograd in `verify_dense_bf16_ce(..., logit_softcap=True)`.
2. **Exact Consistency Across Training, Milestone Evals, `Sphere-SWA`, and Stateless `32K` Scorer (`model.py`, `train.py`)**:
   - Applied identically in `evaluate_doc_set` (used for `steps = {1000, 2000, 3000, 3329}` seen/unseen `<tool_args>` curves and `Sphere-SWA` selection) and `_M.logits` (in-place on `4096`-token FP32 chunks, `0` extra HBM allocation).

## Compliance & Preflight Hardening
- **Pure-Static Causal & Stateless Evaluation:** `budget.json = {"test_time_adaptation": false}`, `0` hand-built copy/TTA modules, `causal_check` `max_diff <= 1e-3`, `nanotb.score --stateless` `max_diff == 0.0`.
- **Zero `dev_access`:** Opens `os.path.join(args.data, "train")` directly without listing or stat'ing parent `args.data`.
- **Preflight Guards (`RECENT_FAILURES.md` N1–N8 & `#92130b5`):**
  - `init_sd` / `init_mtp_sd` cloned onto CPU during `_jit_warmup_once` (`-1.0 GiB` HBM).
  - `n_src_docs` captured before freeing `src_toks, src_offs, src_dec` (`-4.1 GiB` host RAM).
  - Rank-0 `try/except` with `traceback.print_exc` + fallback broadcast around both initial-plan and stage-boundary `broadcast_object_list` collectives.
