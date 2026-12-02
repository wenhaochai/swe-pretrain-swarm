# `sr-25/exp10-b60m-inkling1x-12l1280-pdlw-ctrl`

**Group B — Data Efficiency (`sr-25`, `[B][60m]`, `budget.json: {"test_time_adaptation": false}`)**

Ports Group B's causally verified data-efficiency, curriculum, tokenizer, and optimizer/averaging stack onto a queue-de-conflicted **1-pass Scaled `Inkling 2 Mini` trunk (`12L x 1280D`, `inter = 3840`, `20Q / 4KV`, `hd = 64`, `block = 2`, `loop_num_passes = 1`, `333.42M` static params = `249.54M` non-embed + `83.88M` emb+head)** per the `17:00 UTC` (`Port GAU++ training tricks onto 1-pass Inkling`), `15:40 UTC` (`Inkling WITHOUT the loop`), and `KERNELS.md §3` (`17:43 UTC`) directives.

## Key Design Decisions & `nanotb/343` (`job 5 = 0.12881`) Fixes

1. **Queue-De-Conflicted `12L x 1280D` 1-Pass `Inkling 2 Mini` (`loop_num_passes = 1`)**:
   - Retains the faithful `Inkling 2 Mini` sublayers (`5:1` `SWA-1024 : Full-32K` at layers `{5, 11}`, `1,024`-tap `RelLag` bias, 4-tap static/dynamic K/V + post-branch short convs, `BlockAttnRes` with `block = 2`, softcapped SwiGLU `(4.0, 25.0)`, `SmearGate`), while skipping all 72 dead `MessageGate` + `message_queries` tensors when `loop_num_passes == 1` (`sr-71 #0fcdb9c`).
   - Uses only parity-clean Group D SM90 kernels: step-cached `SPLIT_FAR=True` `inkling_attn_fused` (`0 B` `LOCAL` spill across all 6 Hopper cubins at `GQA=5, HD=64`; CPU `TRITON_INTERPRET` forward+backward relative error `<= 5.07e-7` vs `inkling_attn_ref`), `inkling_attnres`, `inkling_static_sconv`, and `inkling_sconv` (`sr-53` `qkv_fused`/`mlp_fused` and `sr-54` `4-stage sublayers` excluded per `KERNELS.md §3`).
2. **Dynamic Schema-Adaptive `extra/` Discovery + Empty-Call / Review-Loop Truncation (`README.md §1.2`)**:
   - Runtime schema/format probing (`discover_extra_corpora`, zero hardcoded subset/tool/repo names; head+tail `640 B` byte prefilter) accepts 9 compatible corpora, rejects incompatible raw/empty-arg formats (which let `c6` contaminate `nanotb/343`), aligns static `<system>` prompts across all tiers (`SystemBodyMacro` 1-token hit across 70/90 sampled sessions), forward-truncates post-work empty-dict tool turns (`90/90` sessions verified with `0` remaining empty `{}` tool calls and `0` synthetic review loops), and drives `p_extra(t)` (`0.45 -> 0.0` over `[0.58, 0.78]`) from exact live wall-clock `_live_t_frac`.
3. **`Res1-Target-Cooldown` (`t = 0.72`) + Clean Post-Extra `Sphere-SWA` & `PEMA` (`t >= 0.78`)**:
   - Postmortem of `nanotb/343` (`0.12881`): starting `SWA` at `t = 0.72` and `PEMA` at `t = 0.15` averaged `extra/`-contaminated iterates so `final (0.12981)` beat all 10 `SWA`/`PEMA` arms. Here `Res1-Target-Cooldown` activates at `t = 0.72` (`sr-24 nanotb/340`), `extra/` anneals to `0.0` by `t = 0.78`, and both `Sphere-SWA` (`0.79`, `0.87`) and `PEMA` (`t_origin = 0.78`, `gamma in {3.50, 6.94}`) accumulate strictly on clean post-extra target-distribution iterates (`t >= 0.78`), followed by holdout selection + folded `1/tau*` temperature calibration.
4. **Pure-Static Compliance**:
   - `IsoHomoCopyTikTok` `V = 32,768` lossless BPE (`--sys_body_macros 6`), `AgentBOS-CTRL` (`8` training-only control rows stripped before save; `-0.001244` causal win in `nanotb/295` vs `nanotb/320`), `InteriorSinkBOS` + `EvalSinkBOS`, bilateral compile-away `DualSurface`, 14-category `PDLW` + context-only `HomoConj` + detached `TF-MTP-{2,3}`, and norm-preserving `MuonH` + `linear` WSD + schedule-coupled `AdamC` (`emb_wd = 0.015`).
   - Zero copy/pointer/cache/TTA modules (`test_time_adaptation: false`, `dev_access == []`, `causal_check <= 1e-3`, `stateless_check <= 1e-3`).
