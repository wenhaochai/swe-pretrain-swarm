# `sr-22/exp12-b60m-inkling1p-ust13` — `[B][60m]` Pure-Static `18L` Unlooped `Inkling 2 Mini` + `LexSym` + `#33e57c7` Unit-RMS + `UST-13` + `PEMA`/`Sphere-SWA`

## Hypothesis & Group-B Synthesis (`sr-22`, Campaign `speedrun`)

1. **Throughput-Optimal Unlooped `18L x 1p` `Inkling 2 Mini` Trunk (`276.26M` total / `242.19M` non-embed)**:
   - Unlooped (`loop_num_passes=1`) `18L x 1024D` (`inter=3072`, `heads=16`, `kv_heads=4`, `head_dim=64`, `5:1` sliding-1024 : full-32K at layers `[5, 11, 17]`, `n_layers_per_attn_res_block=6`) aligns three 6-layer `BlockAttnRes` blocks so each block ends on a full-32K global retrieval layer, skips all dead `MessageGate` tensors (`0` wasted optimizer state, `#e1e5a3f`), and fits uncheckpointed (`loop_ckpt_mode="none"`) at `32,768` tok/GPU (`<56 GiB` HBM vs `24Lx1p`'s `80 GiB` OOM risk), delivering ~33% more optimizer steps inside the `60m` wall budget.
   - Integrates **Scale-Decoupled Lexical-Symmetry (`LexSym`: `indep_head=False`)** (`embed = z_emb / D`, `lm_head = z_emb / sqrt(D)`), **Unit-RMS Pre-`embed_norm` Scaling (`#33e57c7`)** (`raw_scaled = raw * D` so Step-0 variance `~0.98 >> eps=1e-6`), **Learnable `SublayerScale(2.0, 0.5)`** (`sr-50` 12-seed winner), **`Q-Canon` + `MLP-Canon`**, **`SplitBand` causal sliding attention**, and **Group-D fused `BlockAttnRes` + `K/V sconv` + `attn_fused` kernels** (with unregistered `spec_from_file_location` safe scorer loading).
2. **Constant-`262K` Tok/Step 3-Stage Curriculum (`--stage3_double 0`) + Rank-0 Synced Clock (`#76ce345`)**:
   - Runs `8Kx32 -> 16Kx16 -> 32Kx8` (`grad_accum=1` throughout), doubling optimizer step count during Stage-3 `32K` context + pure-primary WSD cooldown + `Sphere-SWA`/`PEMA` vs `grad_accum=2`, while broadcasting rank-0 `[stop_flag, elapsed_s, tr_toks]` in a single preallocated collective per step.
3. **Zero-Hardcoding `UST-13` Universal Schema Transduction + `ExtraRoleGate` + `/mean_q`-Free `TMSARS` Sampler**:
   - Dynamically profiles `/data/train` at runtime (`SystemBodyMacro` lossless compression of recurring system headers + `CopyTikTok` `V % 128 == 0` vocabulary + primary tool/schema profile), discovers compatible `/data/train/extra/` subsets across all 8 ranks in parallel, transduces foreign view/edit/exec/completion trajectories into the primary corpus schema with `ExtraRoleGate` (`1.15 / 1.10 / 0.35 / 0.45 / 0.00`), anneals `extra/` from `0.46 -> 0.0` over `[0.58, 0.76]` (`2%` momentum-flush buffer prior to `0.78` pure-primary WSD cooldown + re-origined post-extra `PEMA` / `Sphere-SWA`), and folds `DualSurface` + `args_lse0` `HeadMarginal` + `val_sel`-selected `Sphere-SWA`/`BEMA`/`PEMA` + shrunk `1/tau*` into a 100% pure-static checkpoint (`0.000s` eval overhead).

## Attribution (`Builds-on`)
- `sr-07/exp06-a15m-inkling-normfix-dualsurf-subscale-canon@5c7d9b6f` (`#33e57c7`: `LexSym` + Unit-RMS pre-`embed_norm` + `DualSurface` + `HomoConj` + `RowEq-AdamH(0.15)`)
- `sr-50/inkling2-subscale-unloop24-ve-60m` (`SublayerScale(2.0, 0.5)` + unlooped `Inkling 2 Mini`)
- `sr-06/exp04-a60m-inkling2-wide12-subscale-hmarg-smear@76648680` (`#ae6499e`: `extra_anneal_end=0.76 < pema3_start=0.78` post-extra re-origined `Power-EMA` + non-decayed `ArgsOnly-LSE0(8.0)` `head_bias`)
- `sr-24/exp08-b60m-ust13-extrarolegate-inkling16l` & `sr-30/exp08-b60m-inkling16l-ust13-pema` (`UST-13` + `ExtraRoleGate` + 3-bank `PEMA` + `/mean_q`-free `TMSARS` `#6b534f6`)
- `sr-71/d-inkling-fast@2f6ffea5` & `sr-72/d-inkling-attn@a3f0ccec` (Group-D fused `BlockAttnRes`, `sconv`, and sliding `attn_fused` kernels)
