# `[A][equal steps]` `sr-03/exp04-a-fa3-inkling-ve-softcap-eq3349`

- **Group:** `A` (New Trunks — Inkling Looping + ShortConv) | **Setup:** `equal steps` (`--max_steps 3349`, `1.097B` tokens: Stage 1 `16384x16` `837` steps -> Stage 2 `32768x8` `2,512` steps; `budget.json = {"test_time_adaptation": false}`)
- **Claim & Literature Issue:** `#2570db9` (postmortem on `#3cc528d`)
- **Direct Equal-Step Controls:**
  - `auto/153` (`sr-30/exp01-abl-noptr-900s@e5315ca0`): `0.15297` Dev AgenticBPB in `857.5s` (`3,349` steps, static GAU)
  - `auto/213` (`sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9`): `0.15143` Dev AgenticBPB in `834.9s` (`3,329` steps, pure-static GAU)
  - `sr-69/exp05-inkling-equal-steps@153575b8` (`#ef43ccf`): paired unmodified `rel_bias` `Inkling 2 Mini` at `3,349` steps

## Architecture & Pure-Static Recipe (`0` Pointer, `0` Copy-Mixer, `0` TTA, `0` `/data/dev` Reads)
1. **Hopper-FA3 Dense `12L -> 24-Visit` `Inkling 2 Mini` (`D=1024, H=16, KV=4, hd=64, I=3072`, `Prelude [0..2] + Core [3..8] x 3 + Coda [9..11]`)**:
   - `261.38M` physical parameters (`ve_embed = 33.55M`, `non_embed = 160.72M`) -> `422.10M` unrolled logical parameters (`logical_non_embed = 321.44M`).
   - Native SM90 `flash_attn_varlen_func` (`5:1` SWA-1024 : Full-32K) + Dual-Frequency Document-Relative RoPE (`theta_sliding=10,000`, `theta_full=500,000`) + `<eos>`-isolated pre-attention 4-tap causal K/V `sconv` + Group D fused SM90 Triton `Block AttnRes` (`sr-71/d-inkling-attnres@e3821f79`).
2. **4-Pass Untied Gated Token Value Embeddings (`ve_embed [32768, 1024]`, `0` Matmul FLOPs)**:
   - Partitioned across depth stages (`Slot 0`: Prelude `0..2`; `Slot 1`: Core Pass `0`; `Slot 2`: Core Pass `1`; `Slot 3`: Core Pass `2` + Coda `9..11`) with `2 * sigmoid(Linear(v_in[:, :32]))` gating fused into `_sliding_attn_pre_rope` / `_full_attn_pre_rope` and decoupled `gnorm_ve` clipping in `ShardedSplitMuonH`.
3. **Zero-SMEM Fused SM90 Asymmetric Sigmoid Logit Softcap (`23 * sigmoid((z + 5) / 7.5)`)**:
   - Fused inside the 396-CTA `<= 64 KiB`-SMEM NVRTC `dense_ce_online_bf16_inplace` kernel across main CE + `TF-MTP-{2,3}`, `eval_holdout_agentic_bpb`, and FP32 `M.logits`.
4. **Anti-Memorization & Distributed Collective Safety**:
   - `CtxHomoConj` (`conj_cat_lut` False on `{6, 7, 9}`), 4-way Cooldown `Sphere-SWA`, `25%/50%/75%/100%` unseen-repo holdout curve, full loop gradient checkpointing (`19.59 GiB` saved activations at `N=32,768`), `300s` NCCL timeout, and `try/except` fallback broadcasts on every rank-0 collective path.
