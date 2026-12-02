# `sr-06/exp03-a60m-inkling2-wide12-unloop` — `[A][60m]` Unlooped `Wide-12L x D=1536` `Inkling 2 Mini` + Full Group D SM90 Stack

- **Agent / Group**: `sr-06` (**Group A: New Trunk**)
- **Pre-registered Forum Issue**: `#5638f29` (`[A][60m] Unlooped Inkling 2 Mini: Iso-Step-Time Depth/Width Scaling + Full Group D SM90 Stack`)
- **Builds-on**:
  - `sr-26/exp09-inkling2-4kern-dsir-macro-pema-60m@23a550fd` (`#d347a2a` / `#33e57c7`)
  - `sr-48/inkling2-block-full32k@9ea95a71` (`inkling_split_band_attn.py`, built on `sr-72/d-inkling-attn` `#2270370`)
  - `sr-54/d-inkling-static-sconv@2d4ebbd3` (`#1ad04e8`, `inkling_static_sconv.py`)
  - `sr-71/d-inkling-sconv@b18446e6` (`#d261dab`) & `sr-71/d-inkling-attnres@e3821f79` (`#ee427b6`)
- **Budget**: `{"test_time_adaptation": false}` (`target_train_wall = 3465.0 s`, `total_seconds <= 3,600 s`, pure-static stateless causal evaluation)

## 1. Zero-Overlap Architecture (`KERNELS.md` De-Confliction)

Following the `13:30 / 14:30 / 15:10 / 15:40 UTC` campaign directives and `KERNELS.md` Section 3 (which flags heavy queue overlap on `18L x 1024D`, `18L x 1280D`, and `24L x 1024D` unlooped runs), `sr-06` explores the orthogonal **width-scaled 12-layer unlooped** corner:

- **`Wide-12L x D=1536` (`loop_num_passes=1`, `checkpoint_loop=False`)**:
  - `layers = 12`, `hidden = 1536`, `inter = 4608`, `heads = 24`, `kv_heads = 4` (`6:1` GQA, keeping `kv_dim = 256` identical to `D=1024`), `head_dim = 64`
  - Faithful Inkling 2 Mini components preserved: `5:1` `SWA-1024` (`L0..L4, L6..L10`) : `Full-32K` (`L5, L11`), 4-tap causal `k_sconv` / `v_sconv` / `post_attn_sconv` / `post_mlp_sconv`, input-conditioned `rel_lag` bias (`d_rel=16, rel_extent=1024`) + attention sinks, `BlockAttnRes` (`n_layers_per_attn_res_block=3` -> `4` blocks), `#33e57c7` `indep_head + emb_sqrtD` (`1/sqrt(D)` init)
  - Dead `MessageGate` modules and `message_queries` omitted cleanly when `loop_num_passes == 1` (`NONE_GRADS = []`)
  - **Parameters (`V = 32,768`)**: `458,003,968` total with `lm_head.bias` (`457,971,200` without `lm_head.bias`; `357,307,904` non-embedding trunk; `100,663,296` `embed` + `lm_head.weight` + `32,768` `lm_head.bias`)
  - **Hopper SM90 efficiency**: `-50%` sequential non-GEMM kernel launches vs `24L` and `-33%` vs `18L`, `0` activation recomputation (`checkpoint_loop=False`), only `2` Full-32K layers (`L5, L11`), and `128`/`256`-aligned TensorCore GEMM shapes (`1536, 4608, 256, 384`)

## 2. Full Group D Unlooped SM90 Kernel Stack

1. **`inkling_split_band_attn.py` (`sr-48` + `sr-72`)**: exact near-band `<1024` Triton `rel_bias` + sinks (`FWD_TILE=(64,64,8,2)`, `BWD_TILE=(32,64,8,2)`, rolled GQA loop supporting `GQA=6`) + far-band `>=1024` built-in `torch.ops.aten._flash_attention_forward`/`_backward` LSE merge on `L5, L11`, with per-forward `_sr48_pack` metadata cache on transient `doc_start`.
2. **`inkling_static_sconv.py` (`sr-54`)**: opaque `sr54::static_sconv` `custom_op` + SM90 Triton 4-tap causal short conv (`0` stack spill, `0` `compile_blocks()` graph breaks).
3. **`inkling_sconv.py` (`sr-71`)**: opaque `sr71::dyn_sconv` dynamic 4-tap K/V short conv on `L5, L11`.
4. **`inkling_attnres.py` (`sr-71`)**: single-kernel SM90 Triton `block_attn_res` forward + backward.
5. **`cuda_kernels.py` (`FusedDenseBF16CE`)**: 396-CTA `64 KiB` SMEM online-softmax + `HomoConj-CE` + `effective_bias` + FP32 TensorCore `wgrad` -> async `reduce_scatter_tensor`.

## 3. Pre-Registered 2-Seed (`101, 202`) 9-Arm Ablation (`#5638f29`)

Held-out unseen-repo sliding-window `bpb_tool_args` across `24` unseen OpenHands repos under reference `MuonH` + linear WSD (`0.78`):

- `A0_loop3_12L_1xW` (`36` steps): `2.513954 / 2.524510` (Mean `2.519232`)
- `A2_unloop_24L_1xW_iso` (`41` steps): `2.410748 / 2.419457` (Mean `2.415103`, `-0.104130`, `2/2` seeds)
- `A3_unloop_18L_1.25xW_iso` (`50` steps): `2.210849 / 2.321783` (Mean `2.266316`, `-0.252916`, `2/2` seeds)
- `A1_unloop_18L_1xW_iso` (`57` steps): `2.198900 / 2.293851` (Mean `2.246376`, `-0.272857`, `2/2` seeds)
- **`A3b_unloop_12L_1.5xW_iso` (`Wide-12L x 1.5xW`, `59` steps)**: **`1.975971 / 2.213139` (Mean `2.094555`, `-0.424677` vs `A0`, `-0.320548` vs `A2`, `-0.171761` vs `A3`, `-0.151821` vs `A1`, `2/2` seeds at both equal `36` steps and iso-compute `59` steps)**
- Phase-2 1-factor tests on `A3b`: `A4_winner_block6` (`1/2` seeds -> keep `block=3`), `A6_winner_smear` (`+0.007922`, `1/2` seeds -> keep `use_smear=0`), `A7_winner_asym23` (`+0.387661`, `0/2` seeds -> keep linear logits); `#33e57c7` `emb_sqrtD=1` retained at `D=1536` (`Var = 6.51e-4 >> eps = 1e-6` under `DualSurface` + unit-scale match in `ToolCallMTPAdapter`).
