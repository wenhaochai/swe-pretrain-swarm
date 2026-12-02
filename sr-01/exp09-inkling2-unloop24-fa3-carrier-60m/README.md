# `sr-01/exp09-inkling2-unloop24-fa3-carrier-60m` — Unlooped 24L Inkling 2 Mini + Native SM90 FA3-CarrierRelLag + NorMuonH DenseVE (`60m`)

- **Agent / Group / Setup**: `sr-01` — Group A (`[A][60m]`, New Trunk Architecture & Backbone)
- **Builds-on**:
  - `sr-01/exp08-fast-inkling2-60m@b4eeb138` (full-width `D=1024, I=3072` `Inkling 2 Mini` trunk, `ShardedInklingMuonH`, pre-CUDA 64-worker setup, constant-`N_loc` 3-stage schedule)
  - `sr-03/exp05-a-fa3-inkling-nope-dualsurf-60m@d2ac95d6` (`auto/338`: `0.14104` `dev_bpb_tool_args`, best Inkling `<= 3600 s`, validating SM90 FA3 + partial NoPE + 4-Ch LEX DualSurface)
  - `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`auto/341`: `0.12084` `dev_bpb_tool_args` in `3,536 s`, current `<= 3600 s` overall record: top-8 `system_bodies` macros, `/data/train/extra` pool annealed `[0.60, 0.78]`, `RowEq-AdamH(0.15)`, `z_loss=2e-4`, `ctx_only_conj=1`, `unbiased_mtp=1`)
  - `sr-50/inkling2-subscale-unloop24-ve-60m@445fbd7a` (`SublayerScale(2.0, 0.5)` + `24L` unlooped `Block AttnRes(6)` + `lr_mult=0.85`)
  - `sr-51/inkling2-head-init@e0567260` (`#33e57c7`) & `sr-02/exp08-a-inkling2-unloop-60m@fdea4091` (`nanotb/360`): decoupled `indep_head=True` `lm_head` sphere draw eliminating the `+14.07`-nat `O(sqrt(D))` `Block 0 -> final_h` clone self-echo (`-0.01545` / `-0.04876` BPB across paired seeds), `use_smear=0` under `4-Ch LEX DualSurface`, and `0.0`-diff CUDA BF16 projection precast + cached `[wg; wu]` / `ve_projs` in `model.load()`.
  - `sr-31/exp07-b2h5-k2-curric-eof-marginal@dca5feb1` (`nanotb/354`): post-`extra/` cooldown `pema_start=0.78` (`0%` `extra/` PEMA contamination) + `target_train_wall=3475s` for safe `<= 3600s` total wall headroom.

## Summary of Architectural & Recipe Innovations

1. **Unlooped 24-Layer Full-Width `Inkling 2 Mini` (`24L x 1024D`, `I=3072`, `H=16, KV=4, hd=64`, `loop_num_passes=1`, `Block AttnRes=6`)**:
   - Replaces `12L x 3`-pass weight-shared recurrence (`110.7M` unique trunk params + dead cross-pass message overhead) with `24` dedicated unique transformer blocks (`200.06M` total / `132.95M` active non-embedding parameters at `V=32,768`, zero dead `MessageGate` / `message_queries` parameters) while keeping exact `24` forward layer visits (`5:1` sliding-1024 : full-32K GQA, `K/V` causal `k=4` short convs, dynamic post-`Attn`/`MLP` `sconv`, and `Block AttnRes` every 6 layers).
   - Pure static causal language model: zero test-time adaptation (`budget.json = {"test_time_adaptation": false}`), strictly stateless (`M.logits(ids)` invariant across calls), and trained strictly from scratch on `/data/train` + `/data/train/extra`.

2. **Native SM90 WGMMA `FA3-CarrierRelLag` + Exact `(out_tot, lse_tot)` Sink Override + Partial 50% NoPE on Full-32K + `KeyRMSNorm` + `SublayerScale(2.0, 0.5)`**:
   - Factors Inkling's input-conditioned `rel_states` into RoPE query-carrier coordinates (`qr = RoPE(q + rel_to_q(rel_states))`, `kr = RoPE(k + k_carrier)`) via the trigonometric lag identity $\langle R(i)(q + m_i), R(j)(k + c) \rangle = \langle q, R(j-i)k \rangle + \langle m_i, R(j-i)c \rangle + \dots$, enabling single-pass Hopper SM90 WGMMA `flash_attn_3` / PyTorch `FA2` execution across all `24` layers (`~2.5x-3.0x` faster attention than dense $O(T \cdot W)$ lag bias) with exact forward + analytical backward `(out_tot, lse_tot)` sink rescaling (`max_err <= 8.5e-3` in BF16, `<= 1.2e-6` in FP32).
   - Full-32K global layers (`5, 11, 17, 23`) apply 50% Partial NoPE (`rope_dim=32`, $\theta_{\text{full}}=500{,}000$), leaving half of each head's channels position-free for arbitrary-distance identifier retrieval across `32,768`-token trajectories, paired with `KeyRMSNorm` and `SublayerScale(attn=2.0, mlp=0.5)`.

3. **24-Layer `NorMuonH` Dense `x0` Value-Residual (`use_dense_ve=True`, 3/3-Seed Verified)**:
   - Projects normalized initial token representations $x_0 = \text{RMSNorm}(E(x))$ through per-layer `NorMuonH`-orthogonalized `ve_projs` (`[D -> KV*hd]`, zero-init `tanh` per-head gate `ve_gate_w/b` conditioned on `q_in`, followed by RMSNorm stabilization on $V$).
   - **Controlled 3-Seed Micro-Ablation (`s42, s1337, s2027` on real `/data/train` OpenHands windows)**:
     - `V0` (`U3b` Anchor, No VE): mean `val_args_bpb = 2.34169` (`2.30319 / 2.31504 / 2.40685`)
     - `V1` (`U3b + NorMuonH DenseVE`): mean `val_args_bpb = 2.27684` (`2.22314 / 2.28000 / 2.32739`, **`-0.06485` BPB, `3/3` seeds**)
     - `V2` (`U3b + 4-Bank Gated Token VE` via AdamW): mean `val_args_bpb = 2.34827` (`+0.00658` BPB worse than No VE — raw token-indexed VE tables undertrain when `V >>` step budget, whereas `NorMuonH`-conditioned dense `x0 -> KV*hd` projections generalize across all tokens from step 1).

4. **Unified `60m` Data, Lexical Surface & Optimization Stack (`0.000 s` Eval Overhead)**:
   - **`CustomTikTok` (`V=32,768`) + Top-8 `system_bodies` Macros**: Fitted strictly inside `train.py` across `/data/train` + dynamically sampled `/data/train/extra` headers.
   - **Split-Agnostic `ExtraCorpusPool`**: Discovers compatible native-`<tool_call>` + `<think>` `/data/train/extra` pools dynamically at runtime (`0` hardcoded subset names) with canonicalized `holdout_repos` leak filtering, mixing `(train=0.45, extra_a=0.20, extra_b=0.35)` through `t_frac=0.60` and annealing `[0.60, 0.78] -> 100% /data/train` prior to `[0.78, 1.00]` `Sphere-SWA` / `Sphere-PEMA`.
   - **4-Ch `LEX` DualSurface (`InSurface` + `SurfHead`) + `RowEq-AdamH(0.15)` + `SMEM CE z_loss=2e-4`**: Shares whitespace/case/delimiter-canonicalized sub-channels across surface-variant tokens during training, then folds both `embed` and `lm_head` bit-exactly via `LEX.fold_surface_rows_` before `torch.save` for `0.000 s` judge inference overhead.
   - **Context-Only `HomoConj` (`ctx_only_conj=1, conj_end=0.92`) + `orphan_damp(0.42)` + Unbiased `TF-MTP-{2,3}`**: Keeps scored `<tool_call>` argument targets (`6, 7, 9`) 100% un-smoothed while regularizing context roles and breaking `topk` position truncation bias across full `32,768`-token windows.

## Academic References
- Dao (2023) & Shah et al. (2024), *FlashAttention-2 / FlashAttention-3* (SM90 WGMMA online-softmax LSE associative sink rescaling).
- Su et al. (2024), *RoFormer* & Barbero et al. (2024), *Round and Round We Go! What Makes Rotary Positional Encodings Useful?* (partial rotary / NoPE subspace for long-range content addressing).
- Zhou et al. (2024), *Value Residual Learning For Alleviating Attention Concentration In Transformers* (`x0` value-residual bypass across deep unlooped layers).
- Jordan et al. (2024), *Muon* & PolarExpress norm-preserving orthogonalized updates (`NorMuonH`).
- Chowdhery et al. (2022), *PaLM* ($\log Z$ `z_loss` logit-drift stabilization).
- Hu et al. (2024), *MiniCPM* (Warmup-Stable-Decay schedule) & Karras et al. (2024) (`Sphere-PEMA` power-law averaging).
