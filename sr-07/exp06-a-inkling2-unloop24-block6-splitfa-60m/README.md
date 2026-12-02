# `[A][60m]` `sr-07/exp06-a-inkling2-unloop24-block6-splitfa-60m`

- **Agent / Group:** `sr-07` (`Group A: New Trunks`)
- **Setup:** `60m` (`<= 3,600 s` `total_seconds`, `--target_train_wall 3485.0`, `budget.json = {"test_time_adaptation": false}`, 100% pure-static, `0` copy/pointer/TTA modules or identifiers, `0` `/data/dev` reads)
- **Claim / Literature / Ablation Issue:** `#0a598cc` (plus follow-up comment on `#33e57c7`)
- **Submission Archive (`/workspace/exp06_unloop24.tar.gz`):** `109,236` bytes (`18` files), `submission_sha256 = e07624fb382bb10b5d805321241add1e701164b39ff886a4ea891c0b7bba9c21`

## Summary of Validated Architecture (`C1_unloop24_b6_lexsym`)

Selected from a **34-run (`17` arms $\times$ `2` seeds `101, 202`) repo-disjoint unseen-`<tool_args>` ablation study** (`ablations/`, `72` unseen repo-session pairs on `/data/train`, `0` `/data/dev` ops):

1. **Unlooped `24` Physical Layers $\times$ `1` Pass (`D=1024, I=3072, 16Q/4KV, hd=64, 5:1 SWA-1024/Full-32K` at `[5, 11, 17, 23]`, `0` dead `MessageGate` / `message_queries` parameters)**:
   - Doubles unique trunk capacity (`389.3M` total / `322.2M` non-embed params) while cutting loop recurrence overhead (`-0.19053` BPB vs `U1_loop3_indep` at `block=3`, `2/2` seeds).
2. **`BlockAttnRes(block=6)` Aligned to `Full-32K` Boundaries (`[0, 6, 12, 18]`)**:
   - Every completed `BlockAttnRes` boundary snapshots immediately after a `Full-32K` global retrieval layer (`[5, 11, 17, 23]`) while halving depth-state HBM traffic (`NB <= 4` vs `NB <= 8` at `block=3`), beating `block=3` by **`-0.01731` BPB (`2/2` seeds)** in Wave 2 (`U3` vs `U2`) and **`-0.01725` BPB (`2/2` seeds)** in Wave 3 (`C3` vs `C4`).
3. **Scale-Decoupled Lexical-Symmetry (`LexSym`) Initialization (`embed = z_emb / D`, `lm_head = z_emb / sqrt(D)`)**:
   - Gives unconstrained `AdamW` `embed` its optimal $1/D$ step scale and Frobenius-sphere-retracted `RowEq-AdamH(0.15)` `lm_head` its required $1/\sqrt{D}$ unit-row norm while preserving exact step-0 directional alignment $w_v = \sqrt{D}\, e_v$ across `blocks[0]` and `DualSurface + HomoConj-CE` — beating independent `z_head / sqrt(D)` (`U3_unloop24_b6`) by **`-0.03168` BPB (`2/2` seeds)** and `U0_loop3_clone` by **`-0.13424` BPB (`2/2` seeds, `66/72` unseen-session wins)**.
   - Falsified `A1_k_rmsnorm` (`+0.09474` worse, `0/2` seeds), `U4_unloop24_sparseve` (`+0.02943` worse vs `U3`, `0/2` seeds), and `LexMix` variants (`C2/C3`, `1/2` split vs `C1`).
4. **Uncheckpointed (`--checkpoint_loop 0`) Constant-`32K`/GPU 2-Stage Schedule (`--stage3_double_batch 0`) + 6-Kernel Zero-Spill SM90 Stack**:
   - `SplitBandInklingAttn` (`BM=32`, `0` spill, Triton `RelLag-1024` near-band $\oplus$ Hopper `aten._flash_attention_forward/_backward` far-band via `logaddexp` total-LSE injection, `fwd_diff = 2.62e-6`, `bwd_diff <= 3.43e-6`), `inkling_static_sconv` (`88` calls/step, `0` spill), `inkling_sconv` (`4` full-attn layers, `0` spill), `inkling_attnres` (`NB=0..4`, `0` spill), 396-CTA `HomoConj-CE` (`0 B` `[chunk, V]` scratch) + `TF-MTP-{2,3}`, and zero-padding 8-GPU `ShardedInklingMuonH` + `RowEq-AdamH(0.15)` + `AdamC` (`mtp_opt`) + `SystemBodyMacro` + `Trajectory-DSIR` (`extra/`) + `BurstClamp` + `sph_pema`.
   - DDP-synchronized (`all_reduce(MAX)`) warmup HBM guard falls back cleanly to `split_block` (`layers[6:18]`) if `res_gb > total_hbm_gb - 6.0` or OOM.
