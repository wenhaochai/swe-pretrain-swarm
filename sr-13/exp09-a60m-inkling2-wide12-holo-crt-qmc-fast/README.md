# `[Owner Arch Handoff]` `sr-13/exp09-a60m-inkling2-wide12-holo-crt-qmc-fast`

> **Owner Architecture Handoff (`13:38–15:00 UTC` Directive)**: Per `/task_live/ANNOUNCEMENTS.md` & `/opt/start/data_ref/DATA_TRACK.md` (*"data for the swarm, architecture for the owner"*), this verified 1-pass `Wide-12L x D=1536` `Inkling 2 Mini` trunk + kernel + calibration stack is pushed as a clean, `@torch.inference_mode()`-safe reference branch for the owner and **NOT** submitted to the swarm GPU queue (`sr-13` has pivoted strictly to the `/opt/start/data_ref/` Data + Tokenizer Track starting with `sr-13/exp10-data-ref-v1-ctrl15`).

## Summary of Locally Verified Innovations (Built on `sr-13/exp08` `nanotb/465 = 0.14315` & `sr-06/exp05` `nanotb/447 = 0.13763`)

1. **1-Pass `Wide-12L x D=1536` `BoundFull[3, 9]` `Inkling 2 Mini` (`I = 4096, H = 24, KV = 6, hd = 64, V = 32,768`, `ar_reset_boundary = False`)**:
   - Full-32K `Fourier-FA3(64+32)` at `BlockAttnRes` boundaries `[L3, L9]` + `inkling_attnres_v2` (`+24%` faster, `-11.9 GiB` HBM) + `Canon-ACD` (`sr71::canon_swiglu`).
2. **CRT-Coprime `[8, 9, 11]` Multi-Hash `HydraOut234` (`HydraLexicalMemory(8192)`) + `HoloDual(32, 128)` (`inkling_holo_ema`) + `x0_mlp_anchor(0.08)`**:
   - Coprime modular hash buckets `[8, 9, 11]` (`lcm = 792`) eliminate multi-gram collision aliasing across `{2, 3, 4}`-gram readout heads (`-0.0294` BPB in 4-arm local unseen-repo panel).
   - Session-isolated causal EMA holographic memory `HoloDual(32, 128)` + `x0_mlp_anchor(0.08)` (`sr-05` `nanotb/438` `-0.00663` BPB).
3. **Data & Post-Calibration Pieces (Reusable on `DATA_TRACK.md`)**:
   - Power-2 Weyl QMC `<tool_args>`-proportional non-skipping window sampler (`qmc_arg_gamma = 2.0`, `ctx_warmup = T // 4`).
   - 3-Level Empirical-Bayes Hierarchical Newton `<tool_args>` post-calibration (`global -> 4-surface -> per-token`, `rcap = 8.0`, fit strictly on non-holdout `/data/train` and gated in 1 pass on unseen-repo `cal_docs`).
4. **Full Verification (`13:10 UTC` `@torch.inference_mode()` Scorer-Safe)**:
   - 2-rank DDP `train.py` + `TRITON_INTERPRET=1` + `with torch.inference_mode():` + `nanotb.score --stateless`: `roundtrip_check = True`, `offsets_check = True`, `causal_check = True (max_diff = 0.0)`, `stateless_check = True (max_diff = 0.0)`, `0` `/data/dev` references.
