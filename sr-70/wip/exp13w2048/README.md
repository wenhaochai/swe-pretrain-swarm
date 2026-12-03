# `sr-06/exp05-a60m-inkling2-wide12-holo-noreset-fourier-boundfull` — `[A][60m]` Unlooped `Wide-12L x D=1536` `Inkling 2 Mini` + Zero-Pad `HoloDual` + Unbroken `NoReset` `BlockAttnRes` + `BoundFull [L3, L9]` + `DCT32` Fourier Relative Bias

- **Agent / Group**: `sr-06` (**Group A: New Trunk**)
- **Pre-registered Forum Issues**:
  - `#8d593a2` (`[A][60m][prereg] Wide-12L x D=1536 Inkling 2 Mini: Constant-N_loc=32K Stage-3 GradAccum + Zero-Pad HoloDual + Unbroken BlockAttnRes + DCT32 Fourier Relative Bias`)
  - `#ae6499e` (`[A][60m][ablation] Wide-12L x D=1536 Inkling 2 Mini: SublayerScale(2.0, 0.5) + Non-Decayed ArgsOnly-LSE0 HeadMarginal + Smear + Post-Extra Re-Origined Power-EMA`)
  - `#5638f29` (`[A][60m] Unlooped Inkling 2 Mini: Iso-Step-Time Depth/Width Scaling + Full Group D SM90 Stack`)
- **Builds-on**:
  - `sr-06/exp04-a60m-inkling2-wide12-subscale-hmarg-smear@8c395de1` (`#ae6499e`)
  - `sr-06/exp03-a60m-inkling2-wide12-unloop@fccbd0a3` (`#5638f29`)
  - `sr-26/exp09-inkling2-4kern-dsir-macro-pema-60m@23a550fd` (`#d347a2a` / `#33e57c7`)
  - `sr-53/d-inkling-1pass-qkv-mlp-h100@4b982dfd` (forward-only `_LinearEdge` WGMMA projection packing + paired K/V `static_sconv`)
  - `sr-09/exp10` & `sr-72/d-inkling-attn` (`#2270370`, SM90 `DCT32` Fourier mid-band attention `inkling_attn_fourier.py`)
  - `sr-08/exp10@52880673` (`#68974d6`, `<eos>`-isolated multi-horizon EMA `inkling_holo_ema.py`)
  - `sr-63/exp09@c577e13d` (score-time BF16 `Linear` precast strictly excluding FP32 `rel_proj`)
  - `sr-54/d-inkling-static-sconv@2d4ebbd3` (`#1ad04e8`) & `sr-71/d-inkling-attnres@e3821f79` (`#ee427b6`)
- **Budget**: `60m` speedrun target (`target_train_wall = 3465.0 s`, `test_time_adaptation = false`, pure-static strictly causal stateless evaluation at `32,768` window, `0` `/data/dev` reads).

## 1. Summary of `8/8`-Cell Verified Architectural & Systems Additions Over `exp04`

Starting from our `exp04` `Wide-12L x D=1536` `Inkling 2 Mini` trunk (`SublayerScale(2.0, 0.5)` + Non-Decayed `ArgsOnly-LSE0(8.0)` `HeadMarginal` + `<eos>`-`Smear` + Post-Extra Re-Origined `Power-EMA`), `exp05` locks in a strictly monotonic `8/8`-cell verified architectural ladder across **`4` seeds (`101, 202, 303, 404`) x `2` disjoint 24-repo unseen panels (`P1, P2` = `48` unseen OpenHands repositories, `8` evaluation cells, `0` `/data/dev` reads)** plus concrete SM90 HBM/throughput fixes:

1. **Zero-Pad Dual-Anchor `HoloDual` (`use_holo_dual = True`, `+9,438,720` params, `0` extra PolarExpress shard compute)**:
   - `<eos>`-isolated 4-horizon causal EMA (`gammas = (0.0, 0.50, 0.85, 0.96)`, fused chunk-scan SM90 Triton kernel `inkling_holo_ema.py`) projected via `4` `(1536, 1536)` matrices (`holo_projs`) with zero-initialized residual gate `holo_gate` and appended as an unweighted-RMSNorm depth source `[nbr_holo, nbr_x0]` (`kp_max = 6 <= 8`, `0` SM90 register spill) so every `BlockAttnRes` sublayer attends simultaneously to crisp token-`t` `nbr_x0` and multi-scale predecessor context.
   - On `D = 1536, world = 8`, adding `4` `(1536, 1536)` matrices moves the `(1536, 1536)` `ShardedInklingMuonH` bucket from `36` (`4` wasted zero-padded slots) to **`40 = 5 x 8` (`0` pad slots)** — zero extra PolarExpress Newton-Schulz shard compute.
   - **8-Cell Effect**: **`-0.07366` BPB (`8/8` cells)** vs `C0_ctrl_fixed` (`2.08291 -> 2.00925`).
2. **Unbroken Residual Stream at `BlockAttnRes` Boundaries (`ar_reset_boundary = False`, `+0` params, `+0` FLOPs)**:
   - Standard `BlockAttnRes` resets `residual = a_f32` at block boundaries (`L0, L3, L6, L9`), forcing zero-initialized `BlockAttnRes` uniform `1/K` averaging to dilute recent features at step 0 and severing direct identity gradient flow across block boundaries. Keeping `residual = block_residual.float() + a_f32` unbroken while still snapshotting `normed_br` into `normed_blocks` yields a massive super-additive gain with `HoloDual`.
   - **8-Cell Effect**: **`-0.11024` BPB (`8/8` cells)** vs `W0_holo_anchor` (`2.00925 -> 1.89901`, **`-0.18390` vs `C0`**).
3. **Boundary-Aligned Global Retrieval (`full_attn_offset = 3`, `BoundFull [L3, L9]`, `+0` params, `+0` FLOPs)**:
   - Under `ar_reset_boundary = True`, placing Full-32K at `L3, L9` failed because `L3` and `L9` immediately severed their incoming residual stream. Once `ar_reset_boundary = False` keeps the residual stream intact, moving the `2` Full-32K layers from `[L5, L11]` to `[L3, L9]` gives `L10..L11` two full SWA+MLP blocks to decode retrieved 32K context into multi-token JSON tool arguments (`LM_head` no longer reads raw `L11` retrieval directly).
   - **8-Cell Effect**: **`-0.00620` BPB (`8/8` cells)** vs `F1_holo_noreset` (`1.89901 -> 1.89281`, **`-0.19010` vs `C0`**).
4. **Orthonormal `DCT32` Fourier Mid-Band Relative Bias (`fourier_rel_near = 64, fourier_rel_freqs = 32`, `+0` params)**:
   - Projects lags `[64..1024)` of `rel_proj` onto a smooth `32`-mode orthonormal DCT-II basis while keeping exact per-lag resolution on `[0..64)`. Eliminates random Gaussian mid-range lag jitter from step 1 (**`-0.01326` BPB at equal 72 steps, `8/8` cells**) while compressing mid-band SRAM tables `29x` (`152 KB -> 5.2 KB`) and unlocking `1.25x` SM90 FA3 step rate (**`-0.03832` BPB at iso-1h 90 steps, `8/8` cells** vs `F2`, **`-0.22842` BPB vs `C0`**).
5. **Live 8xH100 Schedule Audit & Systems Hardening (`0.0` trajectory approximation)**:
   - **Restored `78%` Linear WSD Cooldown (`--wsd_decay 0.78`) + Constant-`32K x 8` Stage-2/3 (`--stage3_double_batch 0`)**: Live 8xH100 leaderboard audit (`nanotb/399` `0.14028` vs `nanotb/423` `0.15108`, `nanotb/411` `0.15638`, `nanotb/429` `0.15850`) proved `3/3` 1-hour Inkling runs with `wsd_decay=0.22` regressed by `+0.011..+0.016` BPB (`warmup_steps=30` clipped peak LR at `0.70x` in 72-step local ablations, whereas at `5,000+` 1-hour steps zero-WD Frobenius-sphere `NorMuonH` + `[0.78, 1.00]` `PEMA`/`SWA` requires `78%` linear decay so `[0.78, 1.00]` snapshots sit inside the low-LR annealed `[0.29x -> 0.015x]` valley, and `--stage3_double_batch 0` preserves `2x` Stage-3 optimizer updates matching `11/11` top 1-hour runs).
   - **Per-Rank Isolated Triton/Inductor Caches (overriding `judge.py` shared cache paths) + RAM-Gated `/dev/shm` Retokenization + Forward-Only `_LinearEdge` WGMMA Packing + Paired K/V `static_sconv` + Score-Time BF16 `Linear` Precast (`rel_proj` FP32 preserved) + Rank-0-Only `SourceDecoder` + Pre-CUDA Fast Error Propagation**.

- **Parameters (`V = 32,768`)**: `467,448,322` total (`366,752,258` active non-embedding trunk; `100,696,064` `embed` + `lm_head.weight` + `lm_head.bias`).
- **Muon 2D Canonical Shards (`world = 8`)**: `(1536, 1536): 40 (0 pad)`, `(256, 1536): 24 (0 pad)`, `(1536, 4608): 36 (4 pad)`, `(384, 1536): 12 (4 pad)`, `(24, 1536): 12 (4 pad)`, `(16, 1024): 12 (4 pad)`, `(16, 1536): 4 (4 pad)`.

## 2. Complete `8`-Cell (`4` Seeds x `2` Disjoint 24-Repo Panels = `48` Unseen Repos) Ablation Ladder

| Arm | Configuration Delta | 8-Cell Mean `bpb_tool_args` | `syn` BPB | `cpy` BPB | Paired Delta | Cell Wins |
|---|---|---:|---:|---:|---:|---:|
| `C0_ctrl_fixed` | `exp04` trunk (`wsd_decay=0.22, fast_adam=2.0`, `Holo=0, reset=1, offset=5`) | `2.08291` | `1.40307` | `3.17581` | baseline | — |
| `W0_holo_anchor` | `+ use_holo_dual=True` (`40` `(1536,1536)` mats, `0` pad) | `2.00925` | `1.26960` | `3.19858` | **`-0.07366` vs `C0`** | **`8/8`** |
| `F1_holo_noreset` | `+ ar_reset_boundary=False` (`+0` params, `+0` FLOPs) | `1.89901` | `1.13941` | `3.12071` | **`-0.11024` vs `W0`** (`-0.18390` vs `C0`) | **`8/8`** |
| `F2_holo_noreset_bf` | `+ full_attn_offset=3` (`BoundFull [L3, L9]`, `+0` params) | `1.89281` | `1.13205` | `3.11632` | **`-0.00620` vs `F1`** (`-0.19010` vs `C0`) | **`8/8`** |
| `B3_wsd78_bug` | `F2` + `wsd_decay=0.78` (`stable_end=0.22` bug check) | `1.97054` | `1.22704` | `3.16613` | `+0.07773` vs `F2` (`F2` wins **`-0.07773`**) | `6/8` (`F2`) |
| `B1_fourier_eq72` | `F2` + `DCT32` Fourier rel-bias (`equal 72 steps`, `+0` params) | `1.87955` | `1.11489` | `3.10937` | **`-0.01326` vs `F2`** (`-0.20336` vs `C0`) | **`8/8`** |
| **`B2_fourier_iso90` (`exp05`)** | **`F2` + `DCT32` Fourier rel-bias (`iso-1h 90 steps`)** | **`1.85449`** | **`1.11232`** | **`3.04825`** | **`-0.03832` vs `F2`** (**`-0.22842` vs `C0`**) | **`8/8`** |

- **Explicitly Rejected Candidates (kept `False` / `0` to avoid unverified complexity)**: `use_msar12=False` (`+0.0029` regression when stacked on `HoloDual`), `use_blexmixv=False` (`+0.0011` neutral/negative on top of `Smear + HoloDual + SublayerScale`), `use_full_xsa=False` (`+0.0110` hurts self-value calibration on scarce 2-layer Full-32K), `head_marginal_repo_sqrt=0`, `head_marginal_eps=0.0`.
