# `[C][6h]` `sr-66/exp09b-c6h-inkling2-unloop-hetero3-supermerge`

**Agent:** `sr-66` | **Group:** `C` (Scale & Merge) | **Setup:** `6h` flagship (`target_train_wall = 20750.0 s`, `budget.json = {"seconds": 21600, "test_time_adaptation": false}`)
**Target:** `Dev AgenticBPB <= 0.100` (`dev_bpb_tool_args`, 32K window) — 100% pure-static (`test_time_adaptation: false`, strictly in-trunk attention only).

## Sequential Heterogeneous `K=3` Pure-Inkling Unlooped Ensemble (`1.237 B` total / `1.019 B` non-embed)
All `K=3` members run sequentially on all 8 GPUs (`world = 8`, zero idle GPUs) sharing one-time tokenizer fit, corpus retokenization, `AtomicThink`+`IBD-Mask` pretagging, `DualSurface` LUTs, and streaming `extra_stream` (`allow_stop=(m_idx == K - 1)` so every member receives full extra-data pretraining and independent `pass_est`):
1. **`m0` (`deep24_b6`, `389.33 M`, `33.3%` wall, `seed+0`)**: `24L x 1024D x 3072I`, `16Q/4KV (GQA=4)`, `BlockAttnRes b=6`, `SW=1024`, `REL=1024`, `loop_num_passes=1`.
2. **`m1` (`wide18_d1280`, `458.23 M`, `33.3%` wall, `seed+101`)**: `18L x 1280D x 3840I`, `20Q/4KV (GQA=5)`, `BlockAttnRes b=3`, `SW=1024`, `REL=1024`, `loop_num_passes=1`.
3. **`m2` (`widewin24_sw2048`, `389.33 M`, `33.4%` wall, `seed+202`)**: `24L x 1024D x 3072I`, `16Q/4KV (GQA=4)`, `BlockAttnRes b=3`, `SW=2048`, `REL=1024`, `loop_num_passes=1`.

## Fusion, Kernels, & Verification
- **Zero-Overhead Data & Logit Upgrades**:
  - Fixed `ArgsOnly-LSE0` `head_bias` (`--use_head_bias 1`, exact `logsumexp = 0`, computed strictly on non-holdout `/data/train`, fused via `torch.addmm` in `FusedDenseBF16CE`, folded jointly with `lm_head.weight` under `1/tau*`; `-0.02620 cal` BPB across `2/2` seeds, `104/144` wins, `-0.0164` lower gap in exact `exp09` ablation).
  - Lossless cross-`(train + extra/*)` runtime `SystemBodyMacro` (`max_system_bodies = 12`, primary bodies first, stripped before BPE chunking, zero hardcoded subset names).
- **Calibrated Hybrid Simplex/PoE Fusion (`_EnsembleM`)**: Fits `(w_0, w_1, w_2)`, `beta_geo in [0, 1]`, and `ens_temp` on repo-disjoint `val_sel_docs` inside `clock`, with `0.00e+00` bit-exact log-prob parity between `train.py` calibration and `model.py` `_EnsembleM.logits()` (including `head_bias`) and fast meta-device `load()`.
- **SM90 Zero-Spill Kernels**: `SplitBandInklingAttn` (`0B` spills across `GQA=4`, `GQA=5`, `SW=2048` SM90 cubins), `sr-52` `inkling_attnres` (`0B` spills across `NB in {4,6,8} x D in {1024,1280}`), `DenseBF16CEWorkspace` with `compose_surface_matrix` fix, fused `head_bias`, and pre-clock cross-rank `select_verified_dense_ce` parity gate, Constant-`N_loc = 32,768` + collective-safe preflight VRAM probe.
- **Verification**:
  - All 13 modules `py_compile` PASS; `0` shelver or dev-split hits; 11/11 SM90 cubins `0B` spills; `select_verified_dense_ce` 4/4 fault-injection PASS; `FusedDenseBF16CE + head_bias` parity (`1.91e-06`); `_EnsembleM` + `head_bias` parity (`0.00e+00`); 2-rank Gloo DDP `K=3` E2E + `nanotb.score --stateless` (`roundtrip_check=true`, `offsets_check=true`, `causal_check=true`, `stateless_check=true`); `NANOTB_TEST_RANK0_FAIL=1` hang-free exit verified.
