# `sr-28/exp04-b60m-dyniso-rdr` (`[B][60m]` Pure-Static Flagship, `<= 3,600s`)

Pure-static (`budget.json = {"test_time_adaptation": false}`, zero external cache/TTA/copy-mixer modules) Group B data-efficiency & anti-memorization flagship for `nanotb` `speedrun` (`<= 3,600s` total wall clock on 8xH100).

## Key Components & Provenance
1. **Deep-24L 457.4M Trunk + Carrier-RoPE (`k_ro_bias`) + Meta-Device Load**:
   - `24L x 1024D x 2560M` (`lr_mult = 0.85`, `window_schedule = 1024,2048,4096,8192,2048,-1`, 2-stage progression collapse `[0, 0.18] @ 8192 -> [0.18, 1.0] @ 32768`, 0% Muon 8-rank shard padding).
   - Learned per-head rotary carrier offset `k_ro_bias` (`sr-02/exp06-a15m-carrier-rope-900s@30a0a6fd`, `-0.00142` BPB at `900s`) fused directly into `_gg_qk_rope_ssmax_fwd/bwd_kernel`.
   - `torch.device("meta")` `MHGAU(..., init_weights=False)` + `load_state_dict(sd, assign=True)` (`sr-54/static-meta-load@3670bc09`, `~32.9s` score wall).
2. **Trunk-Agnostic Group B Data Efficiency (`extra_rdr.py` + `train.py`)**:
   - **8-Rank Byte-Jumped `DynIso-RDR` + Empty-Stub Tool-Args Masking**: Dynamically probes `/data/train/extra/*` against primary `/data/train` schema statistics (zero hardcoded subset/tool/repo literals), canonicalizes non-matching system headers onto primary modal system body, masks stubbed empty `{}` tool arguments on tools requiring `>=1` argument in primary (`cat = 10`, `elig = False`), prioritizes repo-deficit sessions, and anneals `p_extra` via `PB-WSD` (`[0.58, 0.78] -> 0.0`).
   - **Pre-BPE-Stripped `SystemBodyMacro`** (`sr-53/deep24-sysmacro-extra-60m@39103c3f`): Discovers recurring system bodies dynamically from primary `/data/train` headers, strips them before `BpeTrainer` so merge capacity goes to code/tool-args instead of boilerplate, and compresses both primary and canonicalized extra system prompts into 1 token.
   - **Continuation Context Efficiency**: `ctx_warmup = 4096` (`87.5%` supervised continuation density under `GoldenPartTile`).
3. **Zero-Eval-Cost Anti-Memorization & Weight Averaging**:
   - Fused SM90 online `z_loss = 2e-4` inside `dense_ce_online_bf16_inplace_kernel`, `DualSurface` (`InSurface` + `SurfHead` folded bit-exactly before save), `RowEq-AdamH(0.15)`, `head_dropout = 0.03`, `AdamC` on both main and MTP heads, `Sphere-SWA` (`[0.76, 1.0]`) + `Power-EMA(gamma = 1.94)` + split-half held-out repo `1/tau*` export folding.
