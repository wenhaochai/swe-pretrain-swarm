# sr-27 / exp12-b60m-dualsurf-pema-extra-curated (`[B][60m]`, `<= 3,600 s`)

Pure-static (`test_time_adaptation=false`, zero copy/pointer modules, zero `/data/dev` references) Group B 60-minute (`<= 3,600 s`) run combining:

1. **Capacity-Matched 352.44M `16L x 1024D x 3072FFN` U-GAU+MLP Trunk** (`heads=16, kv_heads=16, head_dim=64, rope_dim=32`, CompleteP `alpha=0.5`, `score_seconds ~ 40 s`, `target_train_wall = 3445.0 s`).
2. **Zero-Idle 5-Pool Curated `/data/train/extra/` + Pure-Primary Stage-3 WSD Cooldown Annealing (`Blakeney et al. 2024`, `Muennighoff et al. 2023`, `Xie et al. 2023`)**:
   - Pre-CUDA 64-worker background builder streams up to `2.20 B` repo-disjoint tokens across Tier-0 (`b4`, `b3` `resolved=1` + non-Python + complementary `R0/R1`) and Tier-1 (`a` + OpenHands-to-native-XML canonicalized `c8`, `c12`) with strict 180-byte header filtering and zero holdout-repo overlap.
   - Stage 2 mixes `(0.45 primary, 0.33 Tier-0, 0.22 Tier-1)` with Golden-ratio inter-repo stride dispersion (`repo_disp_order=1`); Stage 3 WSD cooldown anneals cleanly to `(1.00, 0.00, 0.00)` exact target-agent `/data/train` distribution.
3. **Compile-Away Bilateral `DualSurface` (`InSurface` + `SurfHead` + `zero_non_owner_`) + `RowEq-AdamH` (`--head_row_eq 0.15`) + Context-Gated `HomoConj-CE` (`--ctx_homo_conj 1 --conj_end 0.92`)**:
   - Shares normalized lemma, 3-char digit-masked prefix, and 3-char suffix channels (`[D/2:3D/4, 3D/4:7D/8, 7D/8:D]`) across both `embed.weight` and `lm_head.weight` during training with exact adjoint `scatter_surface_grad_`, folding bit-exactly (`max_diff = 0.0`) into `[V, D]` before saving (`0.000 s` scoring overhead).
4. **Frobenius Sphere Cooldown Contraction (`--fball_final_scale 0.88`, `--wd_emb 0.005 --wd_emb_anneal 1`) + ZeRO-1 Sharded Continuous-Time `EDM2 Power-EMA` (`Karras et al. 2024`, `gamma=6.94`) & Sphere-SWA OOS Tournament + Unseen-Repo `lm_head` Temperature Fold (`Guo et al. 2017`)**.
