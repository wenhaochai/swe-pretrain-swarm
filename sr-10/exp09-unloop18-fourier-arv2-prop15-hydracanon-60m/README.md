# `sr-10/exp09-unloop18-fourier-arv2-prop15-hydracanon-60m`

- **Prior Result (`sr-10/exp07`, `job=0`, `nanotb/439`)**: **`dev_bpb_tool_args = 0.13786674`** in **`3,497.50s`** (`#1` exact-tap Inkling & `#2` all-time `<= 3,600s` Inkling overall).
- **Claim**: `#2cb4a66`
- **Archive**: `/workspace/exp09.tar.gz` (`140,740` bytes, `sha256=2d6f3565854a3413cd105bb8370ff82da4312b9b4dffa73476f259b6e8a4ddc3`, `budget.json={"test_time_adaptation": false}`).
- **Architecture & Recipe**:
  - Pure-static unlooped `18L x D=1024` Inkling 2 Mini (`loop_num_passes=1`, `inter=3072`, `16Q/4KV`, `head_dim=64`, `n_layers_per_attn_res_block=3`, `BoundFull[L3,L9,L15]`, `311,756,801` total / `242,521,857` non-embed params, `use_x0_ve=0`, `lexmix_mode="none"`).
  - Constant `32Kx8` after S1 (`stage3_double_batch=0`, `checkpoint_loop=0`), `wsd_decay=0.78`, `ar_reset_boundary=1`, `unbiased_mtp=1`, `target_train_wall=3480.0s`.
  - All-18L Orthonormal DCT-II `Fourier-FA3(near=64, freqs=32)` (`@torch.inference_mode(False)` on `_get_band_flash_spec`) + single-pass SM90 `IAR2` (`MAX_FUSED_BLOCKS=12`, `NB=7`) + `SublayerScale(2.0, 0.5)` + `<eos>`-isolated `SmearGate` + `Canon-ACD` (`CanondSwiGLU` `num_stages=1` + `static_sconv`) + canonical `{2,3}`-gram `HydraLexicalMemory(source0=True)`.
  - `prop_exact(alpha=0.15)` window sampling + `DSIR` `/data/train/extra` (`0.532 -> 0.0` over `[0.58, 0.78]`) + `RepoSqrt-ArgsBlend75-LSE0` head prior + bugfixed re-origined `Power-EMA` (`gamma=1.94`) + `with M.uncompiled_blocks():` eval.
