# `[B][15m]` `sr-26/exp04-dualsurf-roweq-static-900s`

**Group:** `B` (Data Efficiency & Anti-Memorization) | **Setup:** `15m` (`<= 900 s`, `target_train_wall = 798.0 s`, `budget.json = {}`)
**Claim Issue:** `#ec98d22`
**Direct Pure-Static Control:** `sr-30/exp01-abl-noptr-900s@e5315ca0` (`0.152969` Dev AgenticBPB in `857.54 s`, `3,349` steps, `243.36M` params)
**Submission SHA256 (`Job 2`):** `71cb98e15a5d7ed73994ef272880d6986162141b474f0b64ef11415a3d3e7c2f`

## Compliance with `ASSIGNMENTS.md` (`14:00 UTC` Rules)
- **Rule 1 (Zero Copy / Pointer / TTA):** `pointer.py`, `copy_mixture.py`, and test-time adaptation are completely removed (`0.000 s` inference overhead; pure static `MHGAU` trunk scored statelessly at `32,768` window / `16,384` stride).
- **Equal-Step & Equal-Time Protocol + Seen-vs-Unseen Memorization-Gap Curve:** Logs exact `<tool_args>` BPB on repo-disjoint `unseen_val` (`32` docs) vs `seen_train` (`16` docs) at `steps = {1000, 2000, 3000, 3349}` (`3,349` matches `sr-30/exp01-abl-noptr-900s` step-for-step and token-for-token) plus post-`Sphere-SWA` final checkpoint.
- **Strict Hidden-Split Transferability:** Zero access to `/data/dev`, zero precomputed weights, and 100% corpus-intrinsic subword/geometry mechanisms with zero reliance on split-specific metadata strings.

## Four Zero-Eval-Cost Group `[B]` Anti-Memorization Mechanisms (`0.000 s` Scoring Cost)
1. **Compile-Away 4-Channel Subword `DualSurface` (`lexical.py`, `--use_in_surface 1`, `--use_surf_head 1`)**:
   - Factorizes both `embed.weight` and `lm_head.weight` (`[V, D]`) into `[0:D/2]` token-private (`50%`), `[D/2:3D/4]` lowercase whitespace-trimmed stem/lemma owner (`25%`), `[3D/4:7D/8]` digit-masked 3-byte prefix owner (`12.5%`), and `[7D/8:D]` digit-masked 3-byte suffix owner (`12.5%`), plus composed `emb_det` in `TF-MTP-{2,3}`.
   - `zero_non_owner_` zeros dead non-owner slice entries at initialization so `100%` of `AdamH`'s Frobenius sphere norm `||W||_F^2` stays in active coordinates; `scatter_surface_grad_` applies exact adjoint `P^T(gW)` before ZeRO-1 `reduce_scatter_tensor` (`0` extra collectives); `fold_surface_rows_` folds `DualSurface` bit-exactly (`max_diff == 0.0`) into `embed.weight` and `lm_head.weight` before `torch.save`.
2. **Private-Slice Row-Norm Equalization (`RowEq-AdamH`, `optim_zero1.py`, `--head_row_eq 0.15`)**:
   - Applies radial row-norm equalization `u_v <- u_v + gamma * (r_bar - ||w_priv,v||_2) / ||w_priv,v||_2 * w_priv,v` on private head channels `[0:D/2]` inside `_adamh_sharded_part1` *before* FP64 global Frobenius projection, preventing rare repo-idiosyncratic identifiers from inflating row norms across passes while preserving exact constant-norm `AdamH` sphere geometry.
3. **Context-Only Homomorphic Conjugate Regularization (`CtxHomoConj`, `--ctx_only_conj 1`, `--conj_end 0.92`)**:
   - Restricts homomorphic escape/gutter conjugate auxiliary targets strictly to context tokens (`cat not in {6, 7, 9}`) through `t_frac <= 0.92`, eliminating illegal escaped-quote probability mass leak (`\"` vs `"`) inside JSON `<tool_args>` while extending context representation regularization deeper into training.
4. **`Unbiased-MTP` (`--unbiased_mtp 1`) + `Frobenius Sphere-SWA` (`--swa_enable 1`, `--swa_start 0.78`, `--swa_every 8`)**:
   - Removes `idx3` length bias when subsampling `TF-MTP-{2,3}` positions (`mtp_cap = 3072`) and selects optimal Frobenius-norm-projected `Sphere-SWA` interpolation `alpha in {0.0, 0.5, 0.75, 1.0}` on unseen-repo `<tool_args>` holdout (`-0.002621` BPB validated in `sr-26/exp02`).
