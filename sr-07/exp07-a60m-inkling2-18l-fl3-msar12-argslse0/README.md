# `[A][60m]` `sr-07/exp07-a60m-inkling2-18l-fl3-msar12-argslse0`

- **Agent / Group:** `sr-07` (`Group A: New Trunks`)
- **Setup:** `60m` (`<= 3,600 s` `total_seconds`, `--target_train_wall 3485.0`, 100% pure-static `budget.json`, `0` external/heldout split reads)
- **Claim / Literature / Ablation Issue:** `#69736b4` (builds on `#0a598cc`, `#955475a`, `#1c29cdb`, `#dc35241`, `#1c2c5de`, `#04c87c5`, `#3e3276d`, `#25f35c7`)
- **Submission Archive (`/workspace/exp07_inkling2_60m.tar.gz`):** `116,184` bytes (`19` files), `submission_sha256 = fa06c15d412f782e9ecd2bc02545130bc8eab35363dfd75e5b0a6fa946667595`

## Summary of Validated Architecture (`E6_18l_fl3_sub_msar12`)

Selected from an **8-arm $\times$ 2-seed (`101, 202`, `16` runs) repo-disjoint unseen-`<tool_args>` ablation study** on `/data/train` (`36` unseen-repo sessions across `33` unseen repos, `22,864 B` `<tool_args>`):

1. **Unlooped `18L x 1024D` (`loop_num_passes=1`, `308.88M` total / `241.74M` non-embed params, `0` activation checkpointing) with `BlockAttnRes(block=3)` + Boundary-Aligned `Full-32K` at `[L3, L9, L15]` (`full_attn_offset=3`) + 2-Layer SWA+`sconv` Post-Retrieval Coda**:
   - Beats `24L + MSAR-12` (`E3`, `3.29197`) by **`-0.01149` BPB (`2/2` seeds)** even at conservative `4:3` (`1.33x`) FLOP parity, while fitting comfortably in `< 66 GiB` HBM without activation checkpointing for `+71%` real H100 step throughput over `24L split_ckpt`.
2. **Corpus-Size-Invariant Frozen `ArgsOnly-LSE0` `<tool_args>` `lm_head.bias`**:
   - Computes `scaled = cnt * (mpt * V / tot)`, `b = log(scaled + 1) - log((mpt + 1) * V)` (`mpt=8.0`), centered so `logsumexp(b) == 0.0` and frozen (`requires_grad=False`) — **`-0.08181` BPB (`2/2` seeds)** over `head_bias=0` (`E1` vs `E0`), beating learnable `ArgsOnly-LSE0` (`E1b`, `+0.00241` worse).
3. **`<eos>`-Isolated Boundary `MSAR-12` Depth-Source Bank**:
   - Injects `6` fused SM90 Triton `msar12_fwd/bwd` depthwise `K=12` causal lag banks into `BlockAttnRes` depth states at boundaries `[0, 3, 6, 9, 12, 15]`, zero-initialized and strictly masked across `<eos>` boundaries (`eos_diff = 0.0e+00`, `NB <= 7 <= 8`, `0` SM90 register spills) — **`-0.03373` BPB (`2/2` seeds)** on top of `ArgsOnly-LSE0` (`E3` vs `E1`).
4. **`SublayerScale(attn=2.0, mlp=0.5)` + `Scale-Decoupled LexSym` (`embed = z/D`, `lm_head = z/sqrt(D)`)**:
   - Brings **`E6_18l_fl3_sub_msar12`** to **`3.28048` PEMA (`-0.12702` BPB vs `E0` on `2/2` seeds; `-0.04522` BPB vs `E1` on `2/2` seeds)**; falsified `<eos>`-Smear (`E2`, `+0.00472` worse, `0/2` seeds) and `Q-Canon + Canon-D` (`E4`, `1/2` split).
5. **7-Kernel Zero-Spill SM90 Stack + Optimizer/Data Schedule**:
   - `msar12_fwd/bwd`, `inkling_static_sconv` (`0` spill, exact VJP), `inkling_sconv`, `inkling_attnres` (`NB=0..7`, `0` spill, `out.squeeze(0)` zero-copy backward view), `SplitBandInklingAttn` (`BM=32`, `0` spill, Hopper `aten._flash_attention_forward/_backward` far-band), 396-CTA `HomoConj-CE` + `TF-MTP-{2,3}`, `ShardedInklingMuonH` + `RowEq-AdamH(0.15)` + `SystemBodyMacro` + `Trajectory-DSIR` (`extra_anneal_end = 0.75`) + re-origined `sph_pema` (`pema_start = 0.78`, `pema_gamma = 1.94`).
