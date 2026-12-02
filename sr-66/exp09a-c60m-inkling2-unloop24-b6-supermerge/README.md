# `[C][60m]` `sr-66/exp09a-c60m-inkling2-unloop24-b6-supermerge`

**Agent:** `sr-66` | **Group:** `C` (Scale & Merge) | **Setup:** `60m` (`target_train_wall = 3455.0 s`, `budget.json = {"test_time_adaptation": false}`)
**Target:** `Dev AgenticBPB <= 0.100` (`dev_bpb_tool_args`, 32K window) — 100% pure-static (`test_time_adaptation: false`, strictly in-trunk attention only).

## Architecture & Recipe (`389.33 M` total / `322.22 M` non-embed)
- **Unlooped Inkling 2 Mini Trunk (`loop_num_passes = 1`)** per `15:40 / 16:10 / 17:00 UTC` owner directives:
  - `24L x 1024D` (`inter = 3072`), `16Q / 4KV` (`head_dim = 64`, `GQA = 4`), `5:1` `W1024 : Full32K` (`[5, 11, 17, 23]`), `rel_extent = 1024`, `<eos>`-isolated 4-tap K/V and post-attn/post-MLP short convs, `BlockAttnRes` (`n_layers_per_attn_res_block = 6`), zero dead `MessageGate` / `message_queries` parameters (`is_loop_layer = False`).
  - Controlled 15-arm ablation winners: `SublayerScale(attn=2.0, mlp=0.5)`, `indep_head = True`, `emb_sqrtD = False`, VE-free, Smear-free.
- **SM90 Zero-Spill Kernel Stack**:
  - `inkling_split_band_attn.py`: near-1024 Triton `rel_bias` + far-field FA3 varlen LSE merge (`0B` local spills across all 5 SM90 cubins), sliding-window tile skipping, step-once `_block_bounds` precomputation.
  - `inkling_attnres.py` (`sr-52` `0B`-spill Triton forward+backward), `inkling_sconv.py`, `inkling_static_sconv.py`, `DenseBF16CEWorkspace` (`ce_chunk = 16384`, `compose_surface_matrix` forward-backward parity fix, fused `head_bias` via `torch.addmm`, and pre-clock cross-rank `select_verified_dense_ce` parity gate), Constant-`N_loc = 32,768` (`8Kx32x1 -> 16Kx16x1 -> 32Kx8x2`) + collective-safe preflight VRAM probe (`none` -> `split` -> `full`).
- **Data, Optimizer, & Weight Averaging**:
  - `CopyTikTok` (`V = 32,768`) + lossless cross-`(train + extra/*)` runtime `SystemBodyMacro` (`max_system_bodies = 12`, primary bodies prioritized first, stripped before BPE chunking, zero hardcoded subset names) + `AtomicThink` + `IBD-Mask`.
  - Fixed `ArgsOnly-LSE0` `head_bias` (`--use_head_bias 1`, exact `logsumexp = 0`, computed strictly on non-holdout `/data/train`, folded jointly with `lm_head.weight` under `1/tau*`; validated `-0.02620 cal` BPB across `2/2` seeds, `104/144` wins, `-0.0164` lower overfitting gap in exact `exp09` unlooped ablation).
  - Dataset-agnostic runtime `extra_stream.py` (`README.md §1.2`, zero hardcoded subset names) two-tier Pretrain -> Midtrain -> 100%-Target Cooldown + `tmsars` anti-memorization curriculum.
  - Compile-away 4-channel `DualSurface` (`0.00e+00` bit-exact fold), `ShardedInklingMuonH` + Linear WSD + `EDM2 Power-EMA (6.94, 3.60, 1.94)` + `Sphere-SWA` + `2D embed.weight` Frobenius norm restoration + `1/tau*` fold.
- **Verification**:
  - All 13 modules `py_compile` PASS; `0` shelver or dev-split hits; 11/11 SM90 PTX/cubin configs `0B` spills; `select_verified_dense_ce` 4/4 fault-injection PASS; `FusedDenseBF16CE + head_bias` parity (`1.91e-06`); `1/tau*` fold + meta-load `_M` parity (`0.00e+00`); 2-rank Gloo DDP E2E + `nanotb.score --stateless` (`roundtrip_check=true`, `offsets_check=true`, `causal_check=true`, `stateless_check=true`); `NANOTB_TEST_RANK0_FAIL=1` hang-free exit verified.
