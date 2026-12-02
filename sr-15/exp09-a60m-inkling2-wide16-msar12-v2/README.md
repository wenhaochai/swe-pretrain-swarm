# `sr-15/exp09-a60m-inkling2-wide16-msar12-v2` — Group A 1-Hour Pure-Static Inkling 2 Mini + Boundary `MSAR-12` + `AttnRes-v2`

## Summary
Pure-static from-scratch causal LM built on `exp08` (`Inkling 2 Mini` unlooped `Wide-16L`, `3:1` Hybrid, `4` Full-32K, `D = 1280`) per the `2026-12-02` `16:10 / 17:00 UTC` NextTransformer + 1-pass Inkling directives and `03:55 UTC` single-component isolation rule:

1. **Single-Component Architecture Change (`M1_boundary_msar12`, `--use_boundary_msar 1`)**:
   - Adds an `<eos>`-isolated `K = 12` unit-anchor multi-horizon depth source (`inkling_msar12.unit_msar_12tap`, `0` SM90 register spills) at the `4` `BlockAttnRes` boundaries (`L0, L4, L8, L12`):
     `u_msar[n] = normed_br[n] + sum_{r=0..11} w12[r] * normed_br[n - r] * 1[n - r >= doc_start[n]]`,
     initialized at `w12[0] = 0.0, w12[r] = 2^{-r}` (`r = 1..11`, exact unit RMS `1.0` at `doc_start`), normalized via `unweighted_rms_norm_bf16`, and pushed alongside `normed_br` into `normed_blocks` (`NB <= 8 <= 12`).
   - Adds only `+61,440` FP32 Adam scalar parameters (`+0.015%`, `416,722,432` total / `332,836,352` non-embed), preserves `0.00%` 8-GPU ZeRO-1 Muon padding across all `8` 2D shape buckets, and requires only `4` Triton launches/step (`<0.35 GiB` saved BF16 activations at `32K x 1280D`).
   - **40-Run Paired Unseen-Repo Isolation & Pairwise Suite (`/data/train` only, `0` dev-split reads)**:
     - Round 2 (`4` paired seeds `{0, 1, 2, 3}`):
       - `C0_ctrl_A4` (`exp08` trunk): `[1.01905, 1.02720, 1.04687, 0.95249]` -> **`1.01140`** (`novel_bpb = 1.02823`)
       - **`M1_boundary_msar12`**: `[1.01544, 0.99051, 1.02134, 0.94056]` -> **`0.99196` (`-0.01944` BPB, `4/4` seeds!! `novel_bpb = 0.99257`, `-0.03566` BPB)**
       - Other NextTransformer isolates: `F7_canon_d_mlp` (`0.99598`, `3/4`), `M2_canon_q12` (`1.00567`, `3/4`), `F6_canon_q` (`1.00652`, `3/4`), `F5_canon_ac` (`1.00839`, `3/4`), `F1_canon_a` (`+0.02985` worse), `F2_canon_b_qk` (`+0.02581` worse), `F3_msar_pre` (`+0.05586` worse), `F4_msar_post` (`+0.00977` worse).
       - Pairwise `P2_canon_q_plus_msar` (`0.99209`, `3/4`) gave zero gain over pure single-component `M1_boundary_msar12`, so `exp09` ships `M1_boundary_msar12` alone.

2. **Verified Group D 1-Pass Inkling SM90 Exact-Equivalence Kernel Upgrades**:
   - `inkling_attnres_v2` (`sr-56/d-inkling-1pass-kernels@9525a24f`): single-pass SM90 `BlockAttnRes + RMSNorm` (`nq=1` & `nq=3` tiled `<=128 MiB` scratch, saving ~`7.1 GiB`/step of transient FP32 buffers).
   - `inkling_packed_mlp_control` (`sr-54/d-inkling-sublayers@2cc1b429`): forward-only `[wg; wu]` GEMM packing (`_GateUp`, `0/159` state diffs).

3. **Pure-Static Fast-Lane Compliance**:
   - `budget.json`: `{"test_time_adaptation": false}`.
   - Strictly static `load(ckpt_dir)` and stateless causal `forward(ids)` (`0` dev-split reads).
