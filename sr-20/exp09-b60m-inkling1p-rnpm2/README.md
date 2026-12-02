# `sr-20/exp09-b60m-inkling1p-rnpm2` — Group B 1-Hour Unlooped 1-Pass `16L x 1024D` Inkling 2 Mini + Hopper FA3 Split-Band + `Q-Canon`/`Canon-D` + `RNPM-v2`

## Summary & Citations
Follows up on our collected Group B 1-hour run `sr-20/exp08-b60m-24l-goldentile-dynrnpm@be733111` (`nanotb/345`: **`dev_bpb_tool_args = 0.124121`**, `total_seconds = 3,542.05 s`, `ok = True`, `dev_access = []`), combining `/opt/start/arch/inkling_2_mini` (Apache-2.0, owner directives `08:00`–`16:10 UTC`) with verified components from:
- `sr-20/exp08-b60m-24l-goldentile-dynrnpm@be733111` & `sr-17/exp09a-b15m-sub10-extra-rnpm@1ce1ed2b` (`nanotb/363`, `-0.03177 BPB` on 8xH100): Runtime `README.md §1.2`-compliant **RNPM-v2** `/data/train/extra/` subset discovery & quality-weighted streaming (`a` + 8 clean Tier-B subsets, zero-hardcoding) and `w_tool = 0.16`.
- `sr-69/exp08-inkling-noloop-60m@89eb75f5` (`auto/364`, `0.14900`) & `sr-67/exp08-inkling2-nexttf-60m@230479df`: Unlooped 1-pass `Inkling 2 Mini` trunk (`loop_num_passes=1`, `loop_ckpt_mode="none"`), unit-gain SM90 `canon_sconv` (`Q-Canon` + `Canon-D` at `canon_lr_scale=3.0`), independent `lm_head` + runtime non-holdout `<tool_args>`-only `lse0` `head_bias`, and `ShardedInklingMuonH` + Linear WSD (`0.78`).
- `sr-48/d-split-band-attn@2f990505`: Mathematically exact `SplitBandInklingAttn` on Full-32K layers, upgraded here with a cached **Hopper WGMMA FlashAttention-3** (`kernels-community/flash-attn3` v1) far-band waterfall (`fa_mode=2` with 1-ms CUDA bf16 fwd+bwd numerical parity probe against `aten._flash_attention_forward/_backward`).
- `sr-53/deep24-sysmacro-extra-60m@570f91b9` (`nanotb/341`, `0.12084`), `sr-71/d-inkling-fast@2f6ffea5`, `sr-54/d-inkling-static-sconv@2d4ebbd3`: `IsoHomoCopyTikTok` (`V=32,768`), runtime `SystemBodyMacro`, meta-device `load()`, and exact SM90 `inkling_attnres` / `inkling_sconv` / `inkling_static_sconv` / `docmeta` / `ordered_mix` (`0B` SM90 register spills).

## Key Advances Over `sr-20/exp08` (`0.124121`)
1. **Unlooped 1-Pass `16L x 1024D` (`3:1` SWA:Full `[L3, L7, L11, L15]`, `block=4`, `0.0000%` ZeRO-1 Muon Padding)**:
   - Replaces `18L (5:1, blk=3)` (which padded all 4 `ShardedInklingMuonH` shape groups across `world=8`: `{54, 54, 42, 54}`) with `16L (3:1, blk=4)`, giving `{(1024, 1024): 48, (256, 1024): 48, (16, 1024): 40, (1024, 3072): 48}` — **`0.0000%` padding waste across all 8 ranks**, `+1` global Full-32K retrieval layer (`4` vs `3`), and `+12.5%` faster step rate (`100%` uncheckpointed `loop_ckpt_mode="none"` across all 3 stages `8Kx32x1 -> 16Kx16x1 -> 32Kx8x2`).
2. **NextTransformer `Q-Canon` + Packed `[wg; wu]` `Canon-D` (`use_q_canon=1`, `use_mlp_canon=1`, `canon_lr_scale=3.0`)**:
   - Causal 4-tap `<eos>`-isolated residual `canon_sconv` (`0B` SM90 spills, zero-initialized exact identity at step 0) on attention `Q` and packed `[wg; wu]` SwiGLU pre-activations (`0` `torch.compile` graph breaks).
   - `SublayerScale(2.0, 0.5)` and `n_layers_per_attn_res_block=6` were both falsified on paired 2-seed unseen-repo `/data/train` and excluded (`sublayer_scale=0`, `lexmix_mode="none"`).
3. **Hopper WGMMA FlashAttention-3 `SplitBandInklingAttn`**:
   - Upgrades far-band attention (`> 1,024` tokens, where `rel_bias == 0` identically) on Full-32K layers `[3, 7, 11, 15]` from SM80 FlashAttention-2 to Hopper WGMMA FlashAttention-3 (both during training and standalone `nanotb.score`).
4. **Group B Data & Clock Efficiency**:
   - **RNPM-v2 9-subset `/data/train/extra/` curriculum** (`a` + 8 clean Tier-B subsets, fixing the high-mapping-rate multi-turn cutoff) + `w_tool = 0.16`.
   - **Reclaimed `+24` resolved `/data/train` repos** (`unseen_val_docs=0`, `seen_train_docs=0`, `gap_eval_fracs=""`, keeping `val_sel_docs=24` intact for the 13-candidate tournament + `1/tau*` temperature fold) and synchronized `clock.total()` with `wall_hit` (`target_train_wall=3490.0`, `post_reserve_s=70.0`).
   - **3-Bank Post-Extra Re-Origined Power-EMA**: All 3 Power-EMA banks (`gammas = 6.94, 3.50, 1.94`) start and anchor (`t_origin = 0.78`) strictly at the `100% /data/train` cooldown boundary (`0%` stale extra-data contamination).

## Paired 6-Arm × 2-Seed Iso-Wall Unseen-Repo `/data/train` Falsification
Held-out unseen-repo `/data/train` panel (`V=268`, `T=56`, `56` train sessions, `20` unseen-repo sessions, `1,057` unseen `<tool_args>` bytes, paired seeds `101, 202`, exact `1.125x` iso-wall step ratio `18L=24` steps vs `16L=27` steps):

| Arm | Seed 101 | Seed 202 | Mean `pema` BPB | vs `D0` | vs `D2` | Decision |
|---|---:|---:|---:|---:|---:|---|
| `D0_18L_5to1_blk3` (24 st) | `3.94691` | `3.96895` | `3.95793` | `+0.00000` | `+0.10942` | 18L control |
| `D1_18L_5to1_blk6` (24 st) | `3.92334` | `4.06499` | `3.99417` | `+0.03624` | `+0.14566` | **REJECT (`1/2`, `+0.03624`)** |
| `D2_16L_3to1_blk4` (27 st) | `3.78840` | `3.90861` | `3.84851` | `-0.10942` | `+0.00000` | **KEEP (`2/2`, `0%` Muon pad)** |
| `D3_16L_blk4_qc1` (`+ Q-Canon`, 27 st) | `3.78369` | `3.87949` | `3.83159` | `-0.12634` | `-0.01692` | **KEEP (`2/2`)** |
| `D4_16L_blk4_qc1_sub` (`+ SublayerScale`, 27 st) | `3.96767` | `3.97229` | `3.96998` | `+0.01205` | `+0.12147` | **REJECT (`0/2`, `+0.13839` vs `D3`)** |
| `D5_16L_blk4_qc1_cd1` (`+ Q-Canon + Canon-D`, 27 st) | `3.66490` | `3.82318` | **`3.74404`** | **`-0.21389`** | **`-0.10447`** | **FINAL WINNER (`2/2`)** |
