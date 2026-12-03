# `exp08_a_inkling2_unloop_60m`: Unlooped 16L (`3:1` SWA:Full, `block=4`) Inkling 2 Mini (`D=1024, 282M`) + SM90 + Anti-Mem (`<= 1h`)

Pure-static causal LM (`test_time_adaptation = false`, `0.000 s` evaluation overhead) for **Group A (`New Trunk`)**:

1. **46-Run Multi-Seed (`1337, 2026`) Unseen-Repo `<tool_args>` BPB Discovery (`U16_4full_blk4_f3`)**:
   - `16` physical layers (`D = 1024, I = 3072, H = 16, KV = 4, hd = 64, loop_num_passes = 1`, `0` dead `MessageGate` params); Stage-4 2-seed falsification also rejected pre-`v_sconv` `BoundaryLexMixV` (`1/2` seed split on `DualSurface`).
   - `3:1` SWA-1024 : Full-32K (`sliding_window_pattern = 4` -> `4` Full-32K global retrieval layers at `L3, L7, L11, L15`).
   - `BlockAttnRes` `block = 4` (`(0, 4, 8, 12)` + `final_input_query` = `5` depth states aligned immediately after `embed, L3, L7, L11, L15`).
   - `indep_head = True`, `use_smear = False`, `use_subscale = False`, `checkpoint_loop = False`.
   - **`0.0000%` `ShardedInklingMuonH` ZeRO-1 bucket padding** on `world_size = 8`: `{40, 48, 48, 48}` (`184` 2D matrices = `23` per rank).

2. **SM90 Hopper Kernel Stack & Constant-`N_loc = 32,768` 3-Stage Curriculum**:
   - `inkling_split_band_attn` (WGMMA FA3 far-band + RelLag-1024 near-band with zero-spill, zero-atomic `BIAS_MODE = "hyb"` dense `d_rel_logits` + 2 TensorCore matmuls from `sr-72@a3f0ccec` and `torch.no_grad()` direct forward fast path), `inkling_static_sconv`, `inkling_sconv`, `inkling_attnres`, `FusedDenseBF16CE` (with active `HomoConj-CE` `n_conj_active > 0`), and chunked FP32 TensorCore `torch.mm(..., out_dtype=torch.float32)` logits.
   - `S1` (`[0.00, 0.16)`): `16384 x 16, ga = 1` (`N_loc = 32,768`, `262K` tok/step).
   - `S2` (`[0.16, 0.78)`): `32768 x 8, ga = 1` (`N_loc = 32,768`, `262K` tok/step).
   - `S3` (`[0.78, 1.00]`): `32768 x 8, ga = 2` (`N_loc = 32,768`, `524K` tok/step via `FusedDenseBF16CE` `accum_mode = 1 -> 3`, `grad_scale = 0.5`).

3. **Anti-Memorization & Token Efficiency**:
   - `CopyTikTok` (`V = 32,768`) + dual-corpus `SystemBodyMacro(4)` + `cat=9` empty-`{}` `<tool_args>` demotion + compile-away 4-channel `DualSurface` (`fold_dual_surface_()`).
   - Runtime-discovered `/data/train/extra/` streaming (`cosine -> 0.0` by `t_frac = 0.75`) + Split-A 5-way checkpoint gate (`{raw_final, plain_swa, sph_swa, sph_pema, half_pema}`) + Split-B `1/tau*` calibration.
