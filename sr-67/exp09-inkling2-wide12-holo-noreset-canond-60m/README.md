# `sr-67/exp09-inkling2-wide12-holo-noreset-canond-60m` — Pure-Static Wide-12L×1536D Inkling 2 Mini (1h)

## 1. Summary & Hypothesis
Pure-static (`test_time_adaptation: false`, `seconds: 3600`) unlooped 1-pass **Inkling 2 Mini** (`Wide-12L x 1536D`, `I=4608`, `H=24/KV=4`, `head_dim=64`, `d_rel=16`, `window=1024`, `rel_extent=1024`, `blk=6`, `full_attn_offset=5` -> Full-32K at `[5, 11]`, `468.68M` total / `368.02M` non-emb, `lr_mult=0.86`, `stage3_double=0`, `ce_chunk=16384`, norm-preserving `ShardedInklingMuonH` + linear WSD + `DualSurface` folded into `lm_head`).

Unifies our Wave 1–8b repo-disjoint unseen-repo `/data/train` champion stack with the live `8xH100` `Wide-12L x 1536D` frontier:

1. **Wave 8/8b Super-Trunk Additions (`ar_reset_boundary=False` + `SublayerScale(2.0, 0.5)` + Zero-Pad `HoloDual`)**:
   - **Unbroken `BlockAttnRes` Residual Stream (`ar_reset_boundary=False`, `+0` params/FLOPs)**: Preserves `residual = block_residual.float() + a_f32` across block boundaries while snapshotting `normed_br` into `normed_blocks`.
   - **Per-Channel `SublayerScale(2.0, 0.5)`**: Super-additive with `DCT-II Fourier` + unbroken `BlockAttnRes`.
   - **Zero-Pad Dual-Anchor `HoloDual` (`inkling_holo_ema.py`, `use_holo_dual=True`)**: `<eos>`-isolated 4-rate causal EMA bank (`gammas=(0.0, 0.50, 0.85, 0.96)`) projected via `4` `(1536, 1536)` matrices with zero-init `holo_gate` and prepended as depth source `0` in `normed_blocks` (`KP=8 <= 8`, zero SM90 register spills). Moves the `(1536, 1536)` `ShardedInklingMuonH` bucket from `36` (`4` pad slots) to **`40 = 5 x 8` (`0` pad slots)**.
2. **All-12-Layer Orthonormal DCT-II Split-Band FA3 (`inkling_attn_fourier.py`, `near=64, freqs=32`)**:
   - Exact `64`-tap Triton near-band + rank-`32` orthonormal DCT-II mid-band `[64, 1024)` via native `hd_aug=128` SM90 FA3 + far-band `[1024, 32768)` via `hd=64` SM90 FA3.
3. **Zero-Extra-VRAM Fused `Canon-D + Softcap-SwiGLU` (`inkling_canond_swiglu.py`)**:
   - Single packed `[2*I, D]` WGMMA projection fused with unit-anchor 4-tap `<eos>`-isolated causal depthwise conv and Softcap-SwiGLU `(4.0, 25.0)` (`0.00 GiB` extra activation VRAM, `BLOCK_I=64` divides `4608`).
4. **Boundary `MSAR-12` (`[0, 6]`, `KP=8<=8`) + `BoundaryLexMixV` (`lex=6`) + Exact Per-Head Full-32K `XSA` (`[5, 11]`)**:
   - Every component verified individually positive on top of `HoloDual + NoReset + SublayerScale` in Wave 8b (`3/3` seeds).
5. **Wave 7 Static Readout Calibration Stack (`C10_all3_cap` on `val_sel_docs=32`)**:
   - `2D_LP` (`alpha * W@h + beta * head_bias`, folded) -> 2-fold repo-disjoint CV Empirical-Bayes `ResBias` (folded) -> 2-fold repo-disjoint CV repo-capped prev-id static temperature table `id_inv_tau[x_t]` (`repo_cap=4.0`, strictly causal `0.0`, strictly stateless `0.0`, `<0.05s` eval cost).
   - Wave 7 OOS unseen-repo evidence (3 seeds × 2 disjoint halves = 6 folds): **`-0.06107` BPB (`6/6`)** over 1D `tau`, **`-0.02141` BPB (`6/6`)** over `ResBias`-only.
6. **Extra-Stream Data Hygiene (`extra_stream.py`, `data_utils.py`)**:
   - Exact train-`res1` user-prompt CRC32 dedup (`--extra_dedup_train_res1 1`), verbatim stuck-loop truncation, window-local copy-tag retagging, and clean `extra` cooldown stop at `tf=0.78`.

## 2. Unseen-Repo `/data/train` Ablation Evidence (Wave 8 & 8b, 3 Seeds `[1337, 2027, 4242]`, 79 Unseen Repos)

| Arm | Configuration | Mean `tool_args` | Delta vs Base | Wins | `synth` | `copy` | `all` |
|---|---|---:|---:|---:|---:|---:|---:|
| `W8_0_exp09_base` | `DCT-II + Canon-D + MSAR-12 + LexMixV + XSA` (`ar_reset=True`) | `2.96922` | `+0.00000` | base | — | — | `2.35267` |
| `W8_2_noreset_subscale` | `+ ar_reset=False + SublayerScale(2.0, 0.5)` | `2.94130` | `-0.02792` | `3/3` | — | — | `2.31863` |
| `W8_7_noreset_holodual` | `+ ar_reset=False + HoloDual` | `2.94060` | `-0.02862` | `3/3` | — | — | `2.31612` |
| `W8b_4_super_off5_nolex` | Full super-stack minus `LexMixV` | `2.94041` | `-0.02881` | `3/3` | — | — | — |
| `W8b_3_super_off5_noxsa` | Full super-stack minus Full-32K `XSA` | `2.93972` | `-0.02950` | `3/3` | — | `3.00807` | — |
| `W8b_2_super_off3` | Full super-stack (`full_attn_offset=3`) | `2.93850` | `-0.03072` | `3/3` | `2.58953` | `3.00478` | `2.30795` |
| **`W8b_1_super_off5` (`exp09`)** | **Full super-stack (`ar_reset=False + SublayerScale + HoloDual + MSAR-12 + LexMixV + Canon-D + DCT-II + XSA`)** | **`2.93837`** | **`-0.03085`** | **`3/3`** | **`2.58386`** | **`3.00569`** | **`2.30498`** |

## 3. Pre-Submission Verification
- `py_compile`: all 19 Python modules clean.
- `inkling_holo_ema.py` `TRITON_INTERPRET=1` exact fwd/bwd parity vs `holo_ema_bank_ref` across multi-doc packed chunks: `fwd_max_err=1.79e-7, bwd_max_err=2.86e-6, doc_start_zero=0.0`.
- Production geometry audit (`12Lx1536D`): `468.68M` total / `368.02M` non-emb, `(D,D)_muon=40` (`0` pad), `msar=[0,6]`, `KP=8 <= 8`, `BLOCK_I=64 | 4608`, `BLOCK_D=64 | 1536`, `GQA=6`.
- 2-rank Gloo DDP E2E on 24-doc real `/data/train` split (`<root>/train` resolution): loss descends cleanly, clean checkpoint save and `destroy_process_group`.
- Read-only `0555` isolated `python3 -I` `spec_from_file_location` `model.load()` + official `python3 -m nanotb.score --stateless`: `offsets_check=true`, `roundtrip_check=true`, `causal_check=true (max_diff=0.0)`, `stateless_check=true (max_diff=0.0)`.
- Zero dev-split path references, zero `sys.modules[__name__]`, §1.2 zero-hardcoding compliant, `budget.json = {"seconds": 3600, "test_time_adaptation": false}`.
