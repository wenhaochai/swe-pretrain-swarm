# `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull`

Group A (`sr-03`) 60-minute (`total_seconds <= 3,600 s`, `target_train_wall = 3480.0 s`) pure-static Unlooped `18L x 1` `Inkling 2 Mini` (`D=1024, loop_num_passes=1`) + All-18-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier`, `near=64, freqs=32`) + Boundary-Aligned Full-32K (`[L3, L9, L15]`) + `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate` + `Canon-D` + `Canon-AC` (`inkling_static_sconv`) + `HydraLexicalMemory(8192, source0=True)` + `ArgsOnly-LSE0` `HeadMarginal` + `BurstClamp` + `Trajectory-DSIR` + `Power-EMA`/`SWA` (`test_time_adaptation = false`, `0` dev-split reads).

Builds on:
- `sr-03/exp07-a-inkling24-hm-hydrasrc0-pack-60m@a91cf557` (`HydraMem(source0=True)` + `Canon-D/AC` + `ArgsOnly-LSE0` `head_prior` + packed WGMMA)
- `sr-16/exp08-a60m-inkling2-boundfull-unloop@af9c74d1` (`nanotb/381`, `0.14805` in `3,572.86 s`: `18L x 1` unlooped + `full_attn_offset=3` `[L3, L9, L15]` + `SublayerScale(2.0, 0.5)` + `SmearGate` + `stage3_double_batch=0, checkpoint_loop=0`)
- `sr-08/exp08-a60m-inkling2-unloop-splitband-fa3@4b626835` (`nanotb/380`, `0.15079`: Split-Band FA3 merged-LSE formulation)
- `sr-54/d-sconv-ce-stage-repair@4fa0dae8` (reverse-tap `dx` + full-`N` padded `dw` exact `static_sconv` CPU VJP)

---

## 48-Run (`27` Wave 1 + `21` Wave 2) 3-Seed Unseen-Repo `/data/train` `<tool_args>` BPB Ablations (`0` Dev-Split Access)

Evaluated on `48` `<tool_args>`-active slices across `24` strictly unseen `/data/train` repositories (`2,269` `<tool_args>` tokens, `6,528` `<tool_args>` bytes; trained from scratch on `84` disjoint `/data/train` repos, `290 x 256` packed chunks, `V = 4,096` `CopyTikTok`, seeds `42, 43, 44`):

### Wave 1: Equal-Step (`54` steps) & Iso-1h (`84` steps) Factor Screening (`27/27` Runs)

| Arm | Steps | Params | `s42` | `s43` | `s44` | Mean `<tool_args>` BPB | Delta vs `A0` | Seed Wins | `AllNLL` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0_exp07_exact` (`24L` analog, exact 1024-tap rel bias) | `54` | `1,281,120` | `1.63889` | `1.65152` | `1.65658` | `1.64900` | `+0.00000` | — | `2.7739` | Anchor |
| `A1_fourier_n8_eq` (`fourier_rel_near=8, freqs=4` = `64/32` analog) | `54` | `1,281,120` | `1.63269` | `1.65609` | `1.65555` | **`1.64811`** | **`-0.00089`** | `2/3` | `2.7637` | **Lossless (`-0.00089` at equal steps!)** |
| `A2_fourier_n16_eq` (`fourier_rel_near=16, freqs=4`) | `54` | `1,281,120` | `1.63434` | `1.65572` | `1.65540` | `1.64849` | `-0.00051` | `2/3` | `2.7619` | `near=8` (`64`) slightly better & faster |
| `A3_fourier_n8_iso1h` (`Fourier-FA3` iso-1h step gain) | `84` | `1,281,120` | `1.56414` | `1.60202` | `1.60849` | **`1.59155`** | **`-0.05745`** | **`3/3`** | `2.6060` | **Massive iso-1h win** |
| `A4_blexmixv_x0_eq` (Boundary `LexMix-V` from `x0`) | `54` | `1,289,448` | `1.66606` | `1.65292` | `1.65461` | `1.65786` | `+0.00887` | `1/3` | `2.7841` | Falsified (conflicts w/ `HydraMem(src0)+Canon-AC`) |
| `A5_blexmixv_xhyd_eq` (Boundary `LexMix-V` from `x0+hydra`) | `54` | `1,289,448` | `1.66912` | `1.64890` | `1.64960` | `1.65587` | `+0.00688` | `2/3` | `2.7802` | Falsified |
| `A6_eos_smear_eq` (`<eos>`-isolated `SmearGate` on `24L` solo) | `54` | `1,281,185` | `1.63578` | `1.65610` | `1.66078` | `1.65089` | `+0.00189` | `1/3` | `2.7666` | Re-tested in Wave 2 on `18L + SublayerScale` |
| `A7_shallow_sw4_iso1h` (`16L` analog, `swa_period=4`) | `78` | `1,043,168` | `1.59005` | `1.59660` | `1.56822` | `1.58496` | `-0.06404` | `3/3` | `2.6428` | Motivates `18L x 1` (`swa_period=6`) in Wave 2 |
| `A8_sublayer_scale_eq` (`SublayerScale(2.0, 0.5)` equal steps) | `54` | `1,282,656` | `1.62688` | `1.61837` | `1.64561` | **`1.63029`** | **`-0.01871`** | **`3/3`** | `2.7369` | **Unanimous `3/3` equal-step win** |

### Wave 2: Iso-1h Depth (`24L` vs `18L`), Boundary-Aligned Full-32K, & Synergy Stack (`21/21` Runs)

| Arm | Steps | Params | `s42` | `s43` | `s44` | Mean `<tool_args>` BPB | Delta vs `W0` (`vs A0`) | Wins vs `W0` (`vs A0`) | `AllNLL` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `W0_24L_base_iso1h` (`24L + Fourier-FA3`) | `84` | `1,281,120` | `1.56414` | `1.60202` | `1.60849` | `1.59155` | `+0.00000` (`-0.05745`) | — (`3/3`) | `2.6060` |
| `W1_24L_sub1_off5_iso1h` (`24L + SublayerScale`, stock Full) | `84` | `1,282,656` | `1.57180` | `1.57231` | `1.57356` | `1.57255` | `-0.01900` (`-0.07645`) | `2/3` (`3/3`) | `2.5766` |
| `W2_24L_sub1_off3_iso1h` (`24L + SublayerScale + off=3`) | `84` | `1,282,656` | `1.57687` | `1.59105` | `1.58816` | `1.58536` | `-0.00619` (`-0.06364`) | `2/3` (`3/3`) | `2.5784` |
| `W3_24L_sub1_off3_sm1_iso1h` (`+ SmearGate`) | `84` | `1,282,721` | `1.58059` | `1.59015` | `1.58054` | `1.58376` | `-0.00779` (`-0.06524`) | `2/3` (`3/3`) | `2.5800` |
| `W4_18L_sub1_off2_iso1h` (`18L + SublayerScale`, stock Full `[L5,L11,L17]`) | `106` | `1,105,088` | `1.56119` | `1.58745` | `1.57452` | `1.57439` | `-0.01716` (`-0.07461`) | **`3/3`** (`3/3`) | `2.5243` |
| `W5_18L_sub1_off1_iso1h` (`18L + SublayerScale + BoundFull [L3,L9,L15]`) | `106` | `1,105,088` | `1.55949` | `1.61216` | `1.54939` | `1.57368` | `-0.01787` (`-0.07532`) | `2/3` (`3/3`) | `2.5267` |
| **`W6_18L_sub1_off1_sm1_iso1h` (`exp08` SELECTED WINNER)** | **`106`** | **`1,105,153`** | **`1.56558`** | **`1.59367`** | **`1.54886`** | **`1.56937`** | **`-0.02218` (`-0.07963`)** | **`2/3` (`3/3`)** | **`2.5234`** |

---

## Key Architectural & Kernel Advances in `exp08`

1. **All-18-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier.py`, `--fourier_rel_near 64 --fourier_rel_freqs 32`)**:
   - Decomposes Inkling's `1,024`-tap input-conditioned relative lag bias into:
     - **Near Band `[0, 64)` (`1` Triton key block)**: exact `64`-tap Triton kernel (`BLOCK_M=64, BLOCK_N=64`, `0` block masking loops beyond `1` block).
     - **Mid Band `[64, 1024)` (`960` lags across all `18` layers)**: projects `w_rel[:, 64:1024]` onto a `32`-frequency (`2F = 64` dim) orthonormal DCT-II basis. By trigonometric angle-addition, $c_f(q_i) = u_f(q_i)\cos(\omega_f i) + v_f(q_i)\sin(\omega_f i)$ reduces the `960`-tap input-conditioned relative bias to an exact position-modulated dot product inside a `65`-dim (`64` content + `1` mid-band bias head via `4:1 -> 5:1` GQA) SM90 FlashAttention-3 WGMMA call (`window_size=(959, 0)` on document-interior queries `[doc_start + 64, doc_end)`).
     - **Far Band `[1024, 32768)` (on Full-32K layers `L3, L9, L15`)**: `64`-dim SM90 FlashAttention-3 WGMMA on `[doc_start + 1024, doc_end)`.
     - **Exact Online LSE Merge + One-Time Self-Verifying Oracle**: merges `(out_near, lse_near)`, `(out_mid, lse_mid)`, `(out_far, lse_far)`, and `sinks` in FP32 (`max_out_diff <= 3.93e-06` vs `projected_rel_proj + inkling_attn_ref`), with a cached runtime oracle check verifying both FA3/ATen forward and merged-LSE backward before first GPU dispatch.

2. **Unlooped `18L x 1` Trunk with Boundary-Aligned Full-32K (`L3, L9, L15`) + `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate`**:
   - Places all `3` Full-32K layers (`swa_period=6, full_attn_offset=3 -> [3, 9, 15]`) immediately after `BlockAttnRes(block=3)` summary boundaries (`L0, L3, L6, L9, L12, L15`), with `HydraLexicalMemory(8192, source0=True)` as `normed_blocks[0]` (`nb <= 7 -> kp = 8`, zero register spills in `inkling_attnres.py`).
   - Runs uncheckpointed (`--checkpoint_loop 0 --stage3_double_batch 0`, `N_loc = 32,768`, guarded by an automatic OOM fallback to `split_block` checkpointing if needed).

3. **Exact Reverse-Tap `static_sconv` CPU Fallback (`inkling_static_sconv.py`) & Blockwise $O(N \cdot W)$ Sliding Reference**:
   - Aligns `_cpu_bwd_same` (`lag = 3, 2, 1`, then `+ g * wf[0]` + full-`N` padded `dw` reduction) for `0.0` ULP forward/backward drift vs `static_sconv_ref`, and bounds `_sliding_band_ref_fwd/bwd` to blockwise `BQ = 256` ($O(M \cdot W)$ memory on CPU scoring).
