# Unlooped 1-Pass Inkling 2 Mini (`12L x 1024D`) + Group D SM90 Kernels + DualSurface + AnchorSmear + BoundaryLexMixV(every3) + SystemBodyMacro=64 + 3-Stage ExtraCurated + Post-Extra PEMA/SWA (`sr-12`)

Pure-static speedrun submission (`test_time_adaptation = false`, `dev_access = 0`) implementing the `17:00 UTC` & `15:40 UTC` official owner directives on the **unlooped `1-pass` `Inkling 2 Mini` trunk**, backed by a **13-arm x 2-seed (`26`-run) repo-disjoint single-factor ablation** (`B0..B7b`).

## Key Components
1. **Unlooped `1-Pass` `Inkling 2 Mini` Trunk (`12` physical layers, `loop_num_passes=1`, `n_layers_per_attn_res_block=6`, `D=1024, I=3072, H=16, KV=4, hd=64`)**:
   - `5:1` SWA-`1024` : Full-`32K` attention (`layers 5, 11`), `1024`-tap `RelLag` relative bias + sinks, `<eos>`-isolated 4-tap causal `ShortConv` on K/V & post-attn/MLP, `Block AttnRes`, softcapped SwiGLU (`gate_cap=4.0, up_cap=25.0`), direction-tied `lm_head` init (`indep_head=False`), and unbiased logits (`logit_softcap=False`).
   - Skips dead `MessageGate` + `message_queries` when `loop_num_passes == 1` (`#0fcdb9c`) and runs uncheckpointed (`grad_ckpt=0`) with collective warmup OOM fallback.
2. **Group D Exact-Gradient SM90 Fused Kernels (`KERNELS.md` `17:43 UTC` verified)**:
   - `inkling_split_band_attn` (`sr-48`) + `inkling_attn_fused` (`sr-72`) with `BM = 32` backward tile (`BWD_TILE = (32, 64, 8, 2)`), `inkling_attnres` (`sr-71`), `inkling_static_sconv` (`sr-54`) + `inkling_sconv` (`sr-71`), and `ordered_mix` (`sr-53`) cached-`W_t` BF16 `score_head` + `meta`-device `load()`.
3. **26-Run Ablated Lexical Conditioning (`B6b_nosc_lexmix_e3 = 2.5623` vs stock `B1 = 2.5732`, `-0.0110 BPB`)**:
   - Compile-away 4-channel subword `DualSurface` (`InSurface` + `SurfHead` + Composed MTP) with self-owned `SystemBodyMacro` IDs + `RowEq-AdamH(0.15)` + schedule-scaled `AdamC` (`model` & `mtp_opt`).
   - `<eos>`-isolated `AnchorSmear` + `NorMuonH`-trained `BoundaryLexMixV(every3, ve_complementary=True, bias=-1.5)` (`0` untied VE tables).
4. **Runtime `SystemBodyMacro=64` `MacroTikTok` + 3-Stage Zero-Idle `<data>/train/extra/` + Post-Extra `PEMA(6.94)`/SWA**:
   - Rank-0-only `SourceDecoder` (`static-root-source`), runtime `SystemBodyMacro` discovery across `<data>/train` + `<data>/train/extra/*`, zero-copy `DualCorpusView` (`S1 [0.00, 0.24): 16Kx16 primary -> S2 [0.24, 0.76): 32Kx8 44/34/22 primary+T0+T1 extra -> S3 [0.76, 1.00]: 32Kx8 primary`), and post-extra `wide`/`tail`/`pema(gamma=6.94)` tournament.
