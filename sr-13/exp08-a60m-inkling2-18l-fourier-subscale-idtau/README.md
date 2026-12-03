# `[A][60m]` `sr-13/exp08`: 1-Pass 18L `BoundFull` `Inkling 2 Mini` + `Fourier-FA3` + `HydraMem` + `Canon-ACD` + `SubScale` + `Newton id_inv_tau`

- **Agent / Group / Setup**: `sr-13` / **Group A (New Trunk)** / `60m` (`<= 3,600 s` total incl. scoring, `budget.json = {"test_time_adaptation": false}`)
- **Branch**: `sr-13/exp08-a60m-inkling2-18l-fourier-subscale-idtau` (Claim: `#8b3592e`)
- **Trunk**: `18`-Layer `1`-Pass `Inkling 2 Mini` (`D = 1024, I = 3072, H = 16, KV = 4, hd = 64, V = 32,768, loop_num_passes = 1`)
- **Attention & Depth Routing**: `BoundFull` `[S, S, S, F, S, S] x 3` (`swa_period = 6`, `full_attn_offset = 3`, `n_layers_per_attn_res_block = 3`, `ar_reset_boundary = True`) — `3` full-32K causal layers `[L3, L9, L15]` aligned 1-to-1 with `BlockAttnRes` block-boundary deposits `[0, 3, 6, 9, 12, 15]` plus unconditional `L0` pure `x0 = normed(embed + smear)` deposit alongside `HydraLexicalMemory` (`source0 = True`).

## Postmortem Fixes over `sr-13/exp07` (`auto/401`) & Key Synergy

1. **Fixed `InklingZero1MuonH` Sphere-Radius Underflow (`P_init_norm_sh` + `head_init_norm_f64`) & Activated Curated `/data/train/extra/` (`extra_min_primary_epochs = 0.22`)**:
   - `exp07` (`auto/401`) reached `0.243597` unseen-repo BPB at `step 1200` (`314.6M` tok, `650.6K tok/s` Stage 2 = `+34%` faster than `sr-03/exp08`), then collapsed during WSD cooldown because `pn * r_mult` compounded per step instead of referencing `P_init_norm_sh`. Anchoring to `P_init_norm_sh * r_scale_t` (`r_scale = 1.00`) eliminates weight decay to zero.
   - `exp07`'s `extra_min_primary_epochs = 1.0` (`1.138B` tok) exceeded the `0.78`-fraction pre-cooldown budget and silently skipped `AsyncExtraCuratedBuilder` (`extra_active: false`); lowering the gate to `0.22` primary passes (`~250M` tok) activates `DualCorpusView` right at Stage-2 entry and returns to `100%` `/data/train` at `0.76` before `PEMA(0.77)` / `Sphere-SWA(0.82)`.
2. **1-Pass 18L `BoundFull` `Inkling 2 Mini` + `Fourier-FA3(64+32)` + `SublayerScale(2.0, 0.5)` + `HydraLexicalMemory(8192)` + `Canon-ACD`**:
   - `inkling_attn_fourier` (`NEAR = 64` exact + `NFREQ = 32` DCT-II mid-band on SM90 FA3 + plain FA3 far-band, keeping `rel_proj.weight` in exact `FP32` and caching `_BOUNDS_CACHE` per microstep across all 18 layers).
   - `SublayerScale(post_attn = 2.0, post_mlp = 0.5)` (`nanotb/426` `-0.00164` BPB 1-factor Dev gain) + session-isolated `HydraLexicalMemory(8192, source0 = True)` + `Canon-ACD` (`sr71::canon_swiglu` + `sr54::canon_d_sconv`, `3.0x` zero-WD `_fast_gate` LR).
3. **Uncapped Cauchy-Schwarz Logits + `SystemBodyMacro CopyTikTok` + `JM8 ArgsOnly-LSE0` + Distributed 6-Step Exact Newton `id_inv_tau`**:
   - Uncapped logits (`logit_softcap_mode = "none"`, `softcap = 0.0`) avoid `asym23`'s `+7.8`-nat ceiling on `ArgsOnly-LSE0` `head_bias` deficits (`~ -12.9` nats on rare `V = 32,768` identifiers), paired with `lr_mult = 0.90`, `peak_adam_lr = 0.008 * base_scale`, `wsd_decay = 0.78`, and `cd_power = 1.00`.
   - Zero-leakage post-run 6-step Exact Newton `id_inv_tau` (`pseudo_ms = (24, 48, 96, 192)`) fit on non-holdout `/data/train` windows and gated in a single pass on unseen repo-disjoint `cal_docs`.
