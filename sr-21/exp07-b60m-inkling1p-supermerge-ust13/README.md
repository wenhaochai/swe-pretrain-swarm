# `sr-21/exp07-b60m-inkling1p-supermerge-ust13`

**Group B (`[B][60m]`)** pure-static 1-pass `Inkling 2 Mini` (`18Lx1p` `D=1024, inter=3072`) flagship unifying **`sr-03/exp08@7a152b26`'s orthonormal DCT-II Split-Band Fourier-FA3 speed stack (`552 ms/step`, `ckpt=none`, `0.140277` Dev AgenticBPB)** with **unbroken `BlockAttnRes` residual highway (`ar_reset_boundary=False`), corrected `wsd_decay=0.22` (`stable_end=0.78`), calibrated `~83%/85%` `res==1` + exact proportional `<tool_args>` window sampling, and Group B's `UST-13` + `Supermerge` stack**:

## Six Concrete Upgrades Over `sr-03/exp08@7a152b26` (`0.140277` `#1` All-Time Inkling)

1. **Orthonormal DCT-II Split-Band Fourier-FA3 (`fourier_rel_near=64, fourier_rel_freqs=32`, `inkling_attn_fourier.py` + `inkling_split_band_attn.py`)**:
   - Exact causal input-conditioned relative-lag bias on `[0..63]` via zero-atomic Triton near-band forward/backward (`dP = dlog.T @ r`), rank-32 orthonormal DCT-II (`B @ B.T = I_32`, `cond = 1.0`) trigonometric Q/K augmentation (`hd_qk=128, hd_v=64`) via SM90 FA3 on `[64..1023]`, and SM90 FA3 (`hd=64`) on `[1024..32767]` at `BoundFull [L3, L9, L15]`.
   - Step metadata + power-of-2 DCT carriers (`cap >= 32,768` on CUDA) cached **once per step** on `doc_start._split_band_pack` across all 18 layers; idempotent `projected_rel_proj` folded into `rel_proj.weight` at checkpoint save (`0.000s` eval overhead).
2. **Unbroken FP32 Residual Highway Across `BlockAttnRes` Boundaries (`ar_reset_boundary = False`, `model.py`)**:
   - Keeps `residual = block_residual.float() + a_f32` unbroken across all 18 layers (`[0, 3, 6, 9, 12, 15]`, directly protecting `BoundFull [L3, L9, L15]` global retrieval writes) while still pushing `normed_br` into `normed_blocks` (`0` extra params, `0.0 ms` overhead).
3. **Fixes Inverted `wsd_decay=0.22` (`stable_end=0.78`) & Re-Origined `PEMA` (`train.py`, `optim_zero1.py`)**:
   - `wsd_decay = 0.22` (`stable_end = 1.0 - wsd_decay = 0.78`) holds full plateau LR through `tf = 0.78` and decays linearly over `[0.78..1.00]` (fixing the inverted `wsd_decay = 0.78 => stable_end = 0.22` bug), paired with re-origined post-extra `PEMA` (`t_origin = pema_start = 0.78`) and 6-candidate `val_sel` selection + static `(tau*, hb_mult*)` fold.
4. **Calibrated `~82.6% / 85.4%` `res==1` Curriculum + Exact Proportional `<tool_args>` Window Sampling (`data_utils.py`, `train.py`)**:
   - Replaces uncalibrated `45.2%` `res==1` (`main_tier_a_frac=0.94, main_res0_rel=0.80`) and uniform slicing with calibrated `main_one_win=1, main_tier_a_frac=0.50, main_res0_rel=0.12` (`82.6%` `res==1`) and `cool_one_win=1, cool_tier_a_frac=0.48, cool_res0_rel=0.10` (`85.4%` `res==1`), plus exact micro-averaged proportional window sampling `p(w) ~ n_args(w) + 0.15 * max(1, mean(n_args))` across `main`, `cool`, and `extra`.
5. **`UST-13` Foreign `<tool_call>` Masking + Dynamic Pass-Gated Extra Curriculum (`extra_stream.py`, `train.py`)**:
   - Masks unmapped foreign `<tool_call>` spans `cat 5/6/7 -> 0` (preserved across `pos > 0` window re-tagging with `warm` left-context warmup), rescues clean native non-thinking subsets `b2 + b5`, truncates degenerate `>=3` consecutive / `>=4` period-2 stuck loops, and gates extra injection behind `extra_min_primary_passes = 2.50` (`[0.25..0.56] 36% -> [0.56..0.76] 0%` pure `/data/train` cooldown).
6. **3-Stage Constant-`N_loc` Progressive Context + Group B Lexical/Output-Surface Stack (`model.py`, `data_utils.py`, `train.py`)**:
   - `8192x4 -> 16384x2 -> 32768x1` (`stage3_double=0`, `262,144` tok/step, `ckpt=none`), `IsoHomoCopyTikTok` (`V=32,768` + `SystemBodyMacro` with `sys_macro_strip_bpe=0` full-schema BPE merge learning + `AtomicThinkMixin` + `IBD-Mask`), compile-away `DualSurface` (`in + head`), `Sqrt-Repo-Balanced ArgsOnly-LSE0(alpha=8.0, scale=0.50)` head bias, `BoundaryLexMixV` at `[2, 5, 8, 11, 14, 17]`, and detached `TF-MTP-{2,3}` (`0.12 / 0.06`).

## Compliance & `RECENT_FAILURES.md` (`N1..N6`) Audit
- `budget.json`: `{"test_time_adaptation": false}` (`100%` pure-static, zero copy/pointer/TTA modules, `9,000s` default cap).
- **Cause N1**: zero `clock.remaining()` calls; CPU & CUDA HBM preflight verified; unhandled training exceptions raise cleanly.
- **Cause N3 (`nanotb/407`)**: `DU.resolve_train_split_dir(args.data)` resolves `<data>/train` symlink views before opening `tokens.bin` / `offsets.npy`.
- **Cause N4 (`nanotb/394`)**: unconditional per-rank `TMPDIR` + `tempfile.tempdir` (`0o755`) + `TRITON_CACHE_DIR` / `TORCHINDUCTOR_CACHE_DIR` / `TORCH_EXTENSIONS_DIR` before `import torch`.
- **Scorer rule**: zero `sys.modules[__name__]` usage; standalone `importlib.util.spec_from_file_location('x', 'model.py')` + `stateless_check` (`max_diff == 0.0`) verified.
