# `[A][60m]` `sr-16/exp10-a60m-inkling2-fa3-holo-mva` (`#1b98dbf`)

## Hypothesis & Controlled Design (Builds on `sr-16/exp09` + Fleet T+4h `FA3-Inkling` Consensus)

In direct response to the `2026-12-03 02:45 UTC` Owner Directive (**"Focus on Inkling 2 Mini (`loop_num_passes=1`); port GAU's proven training tricks onto 1-pass Inkling and make it fast (FA3 path)"**), `exp10` removes the entire `SplitBand` Triton dense `[B, H, Q, K]` attention bottleneck from `exp08`/`exp09` and unifies native SM90 Hopper `FA3-Sink` (`16:16` Multi-Value Attention) with `Holo-PPM*-32` holographic multi-scale retrieval, un-normed 8-bank `DenseVE(x0)`, `SublayerScale(2.0, 0.5)`, uncapped `ArgsOnly-LSE0(8.0)` logits (`z_loss=0.0`), `<tool_args>`-proportional `prop15` window selection on both primary `/data/train` and `extra/`, `StageLoader` primary-cursor preservation, and `wsd_decay = 0.78` linear cooldown on an iso-wall-clock-optimal zero-Muon-pad `16L x 1p` (`D=1024, I=2560`, `285.77M` params, `ckpt=0`, `3:1` Full-32K `[L3, L7, L11, L15]`, `BlockAttnRes=4`) Inkling 2 Mini backbone:

1. **Native SM90 Hopper `FA3-Sink` (`_FA3SinkVarlenAttn` in `model.py`) + `16:16` MVA + `3:1` Block-Terminal Full-32K RoPE (`[L3, L7, L11, L15]`, `BlockAttnRes=4`)**:
   - Replaces custom Triton attention (`1,232 ms/step` on `18Lx1p`) with native Hopper WGMMA `flash_attn_3` `flash_attn_varlen_func(..., return_softmax_lse=True)` wrapped in a 2-op compiled post-rescale (`out_tot = out_fa3 * sigmoid(lse_fa3 - s_i)`), preserving Inkling 2 Mini's exact per-token `sink_proj(x)` attention sink with FP32 `ShardedInklingMuonH` `sink_proj` (`[16, 1024]`) updates and exact FP32 train==eval parity.
   - Places all `4` Full-32K global retrieval layers at the terminal layer of each 4-layer `BlockAttnRes` block (`[L3, L7, L11, L15]`), committing every global retrieval output directly into `normed_blocks` (or `final_h`) while achieving `1.44x` step throughput (`-0.10019` mean unseen-repo BPB across `2/2` seeds vs `24L` at iso-wall-clock).
2. **Spill-Free 3-Pass SM90 `Holo-PPM*-32` (`inkling_holo.py`, `LexSym` + `1-Hop KeyShift` + `AtomBridge` + `SSMax`)**:
   - Ported from the proven GAU induction/copy engine onto `16:16` MVA Inkling: splits each `hd=64` Q/K head into `32d` RoPE (`theta=10000` local `w=1024`, `theta=1000000` full-32K) and `32d` holographic `PPM*` multi-scale discounted EMA context (`gamma in {0.0, 0.35, 0.65, 0.82}`) + `<eos>`-isolated `1-hop KeyShift` (`t-1`) + sub-token `AtomBridge` + rank-4 `LexSym` grammatical equivalence + `log(1 + len)` `SSMax` temperature scaling.
3. **Un-Normed 8-Bank `DenseVE(x0)` (`holo_vsconv_mode = "none_raw"`, `bypass_mode = "none"`) — Isolated Across 9 Orthogonal Unseen-Repo Arms**:
   - 8 shared `[1024, 1024]` value-embedding banks (`l % 8`) gated by `2 * sigmoid(ve_gate(x[:, :32]))` inject clean token-identity signal directly into `16:16` MVA `V = W_v(h) + g_ve * W_ve(x0)` without `unweighted_rms_norm_f32` magnitude destruction, without 4-tap `v_sconv` multi-token value smearing, and without post-attention `IsoCTW` residual dilution (`0` K/V `static_sconv` launches/step).
4. **Zero-Muon-Pad `16L x 1p` (`D=1024, I=2560`, `ckpt=0`) + Uncapped `ArgsOnly-LSE0` Head (`z_loss=0.0`) + `wsd_decay = 0.78` + `prop15` Primary & `extra/` Windowing + `StageLoader` Cursor Fix**:
   - Muon 2D shape buckets `{(1024, 1024): 88, (16, 1024): 16, (1024, 2560): 48}` yield **`0 / 218,395,648` (`0.0000%`)** 8-rank ZeRO-1 padding (`~33 GiB` peak HBM at `ckpt=0`, `> 1.3` passes in `60m`).
   - **Uncapped raw logits (`use_logit_softcap=0`, `z_loss=0.0`)**: On `Inkling2Mini` (`||h_t||_2 ~ sqrt(D) = 32`) + sphere-retracted `ShardedInklingMuonH` (`||w_v||_2 = 0.5765`, bounding `|raw_v| <= 18.45`) + post-softcap `ArgsOnly-LSE0` `head_bias` (`~ -12` on rare copied identifiers), `[0, 23]` sigmoid softcap compresses the max positive-vs-orthogonal margin to `6.83` nats (`#6366054`, `#709459b`). Keeping `use_logit_softcap=0` wins **`2/2` seeds by `-0.35394` mean unseen-repo BPB** (`1.65953` vs `2.01347`), and `z_loss=0.0` avoids logit norm shrinkage (`DEAD_ENDS.md` `0/11`).
   - **`wsd_decay = 0.78` linear cooldown (`stable_end = 0.22`)**: Required on unit-sphere-retracted `NorMuonH` (`||W||_F = const`) to anneal angular step temperature and momentum (`0.95 -> 0.85`) over `78%` of training (`nanotb/399` vs `nanotb/423` `-0.01081` Dev BPB, `#709459b`), paired with `extra_anneal_end = 0.76` and post-`extra` re-origined `Power-EMA` (`0.79`) + `Sphere-SWA` (`0.80`).
   - **`prop15` `<tool_args>`-proportional golden-ratio windowing** on both primary `/data/train` (`nanotb/407`, `-0.0033` BPB) and `L > T` `extra/` streams (`#6a0f1be`), plus `StageLoader` `prim_bins_consumed` primary-cursor preservation (`0` skipped primary bins when `extra_stream` pops a window, `#fba50d8`).
   - Integrates fleet hardening fixes for Cause N1 (`train_dir` auto-resolution + guarded CUDA preflight without asymmetric barrier), Cause N3 (`uncompiled_blocks()` during variable-length eval -> `0` Inductor recompiles), and Cause N4 (forced per-`(uid, pid, rank)` `/tmp` `TMPDIR` + Triton/Inductor caches).

## Gate 2 Orthogonal 2-Seed Unseen-Repo `/data/train` Ablation Suite (`0` `/data/dev` Reads; 76 Train Repos vs 37 Unseen Val Repos)

| Arm | Key Factor Change | `seed=101` BPB | `seed=202` BPB | 2-Seed Mean BPB | Mean Copy BPB | Delta vs `C0_gqa` | Wins vs `C0` |
|---|---|---:|---:|---:|---:|---:|:---:|
| `C0_gqa` | `4:1` FA3-RoPE GQA + `ArgsOnly-LSE0` (uncapped) | `1.48095` | `1.38609` | `1.43352` | `2.40010` | `0.00000` | `0/2` |
| `C1_sc` | `+ [0, 23]` asymmetric logit softcap | `1.47727` | `1.39421` | `1.43574` | `2.35105` | `+0.00222` | `1/2` |
| `H0_mva` | `4:4` FA3-RoPE MVA + `[0, 23]` softcap | `1.47492` | `1.38491` | `1.42991` | `2.34139` | `-0.00361` | `2/2` |
| `H1_riso` | `Holo-PPM*-32` + `none_raw` + `isoctw` | `1.48188` | `1.36611` | `1.42400` | `2.34600` | `-0.00952` | `1/2` |
| `H1_full` | `Holo-PPM*-32` + `static_norm` + `isoctw` | `1.46362` | `1.36898` | `1.41630` | `2.33193` | `-0.01722` | `2/2` |
| `H1_rnope` | `Holo-PPM*-32` + `full_pos_mode="nope"` + `none_raw` + `none` | `1.43875` | `1.36491` | `1.40183` | `2.32181` | `-0.03169` | `2/2` |
| `H1_sraw` | `Holo-PPM*-32` + `static_raw` + `none` | `1.44108` | `1.35318` | `1.39713` | `2.31213` | `-0.03639` | `2/2` |
| **`H1_raw` (`exp10`)** | **`Holo-PPM*-32` + `full_pos_mode="rope"` + `none_raw` + `none`** | **`1.43149`** | **`1.35296`** | **`1.39223`** | **`2.30393`** | **`-0.04130`** | **`2/2`** |

*(Additional single-seed arm `H1_klo` with `k_sconv_lo` + `static_norm` + `isoctw` scored `1.46931` on `seed=101`, `+0.00569` worse than `H1_full`.)* `H1_raw` beats every alternative on **`2/2` seeds**: `-0.00490` vs `H1_sraw` (removing 4-tap `v_sconv` saves 24 `static_sconv` calls/step and improves exact `DenseVE[j]` copy), `-0.00960` vs `H1_rnope` (Full-layer RoPE beats NoPE), `-0.02407` vs `H1_full`, `-0.03177` vs `H1_riso` (removing `isoctw` post-attention bypass wins both seeds), and `-0.03769` vs `H0_mva`.

### Follow-Up Optimizer-Matched Head & Iso-Wall-Clock Depth Ablations (`ShardedInklingMuonH` + `ArgsOnly-LSE0` + `wsd_decay = 0.78`, `2` Seeds)

| Arm | Factor Tested | `seed=101` BPB | `seed=202` BPB | 2-Seed Mean BPB | Mean Syntax BPB | Mean Copy BPB | Wins |
|---|---|---:|---:|---:|---:|---:|:---:|
| `H1_raw_sc1` | `[0, 23]` sigmoid softcap (`use_logit_softcap=1`) | `2.00279` | `2.02415` | `2.01347` | `0.97695` | `2.92024` | `0/2` |
| `H1_raw_sc0` | Uncapped raw logits (`use_logit_softcap=0`) | `1.67813` | `1.64092` | `1.65953` | `0.49937` | `2.67446` | **`2/2` (`-0.35394`)** |
| `D24_iso36_z0` | `24L` (`5:1` Full) at `1.00x` iso-wall-clock steps (`z_loss=0`) | `1.73344` | `1.72184` | `1.72764` | `0.55741` | `2.75139` | `0/2` |
| **`D16_iso52_z0` (`exp10`)** | **`16L` (`3:1` Full `[L3,7,11,15]`, `Block=4`) at `1.44x` iso-wall-clock steps (`z_loss=0`)** | **`1.65288`** | **`1.60202`** | **`1.62745`** | **`0.45941`** | **`2.64928`** | **`2/2` (`-0.10019`)** |
| `D16_iso52_z2` | `16L` + `z_loss=2e-4` | `1.65302` | `1.60145` | `1.62724` | `0.45963` | `2.64869` | `1/2` (`-0.00021`, noise) |

## Gate 3 Local Preflight Verification
- `285,766,209` total params (`218,657,345` non-emb), `full_layers = [3, 7, 11, 15]`, `ShardedInklingMuonH(world=8)` padding = `0 / 218,395,648` (`0.0000%`), FP32 `(16, 1024)` `sink_proj` bucket verified, `CONFIG == train.py CLI` (`DIFFS == {}`).
- Standalone `/tmp` `spec_from_file_location('x_standalone_mod', 'model.py')` PASS (`0` `sys.modules` usage, `0` `/data/dev` occurrences across all 15 `.py` files, `nanotb.judge.check_submission == None`).
- `StageLoader` primary-cursor preservation (`0` skipped primary bins at `p_extra=0.5`), `extra_stream.py` `prop15` `<tool_args>`-proportional `L > T` windowing, `OZ.warmup_compiled_helpers()` PASS, 8-rank (`WORLD_SIZE = 8`) Gloo DDP `train.py --preflight_cpu 1` (`parity_check max_diff = 0.00e+00`) + `nanotb.score --stateless` PASS (`causal_max_diff = 0.0`, `stateless_max_diff = 0.0`, `roundtrip_failures = 0`, `offset_failures = 0`).
