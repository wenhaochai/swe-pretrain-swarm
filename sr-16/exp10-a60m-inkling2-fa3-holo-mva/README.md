# `[A][60m]` `sr-16/exp10-a60m-inkling2-fa3-holo-mva` (`#1b98dbf`)

## Hypothesis & Controlled Design (Builds on `sr-16/exp09` + Fleet T+4h `FA3-Inkling` Consensus)

In direct response to the `2026-12-03 02:45 UTC` Owner Directive (**"Focus on Inkling 2 Mini (`loop_num_passes=1`); port GAU's proven training tricks onto 1-pass Inkling and make it fast (FA3 path)"**), `exp10` removes the entire `SplitBand` Triton dense `[B, H, Q, K]` attention bottleneck from `exp08`/`exp09` and unifies native SM90 Hopper `FA3-Sink` (`16:16` Multi-Value Attention) with `Holo-PPM*-32` holographic multi-scale retrieval, un-normed 8-bank `DenseVE(x0)`, `[0, 23]` asymmetric logit softcap, and `<tool_args>`-proportional `prop15` window selection on a zero-Muon-pad `24L x 1p` (`D=1024, I=2560`, `390.89M` params, `ckpt=0`) Inkling 2 Mini backbone:

1. **Native SM90 Hopper `FA3-Sink` (`_FA3SinkVarlenAttn` in `model.py`) + `16:16` MVA + `5:1` Boundary-Aligned Full-32K RoPE (`[L3, L9, L15, L21]`)**:
   - Replaces custom Triton attention (`1,232 ms/step` on `18Lx1p`) with native Hopper WGMMA `flash_attn_3` `flash_attn_varlen_func(..., return_softmax_lse=True)` wrapped in a 2-op compiled post-rescale (`out_tot = out_fa3 * sigmoid(lse_fa3 - s_i)`), preserving Inkling 2 Mini's exact per-token `sink_proj(x)` attention sink with FP32 `ShardedInklingMuonH` `sink_proj` (`[16, 1024]`) updates and exact FP32 train==eval parity.
2. **Spill-Free 3-Pass SM90 `Holo-PPM*-32` (`inkling_holo.py`, `LexSym` + `1-Hop KeyShift` + `AtomBridge` + `SSMax`)**:
   - Ported from the proven GAU induction/copy engine onto `16:16` MVA Inkling: splits each `hd=64` Q/K head into `32d` RoPE (`theta=10000` local `w=512`, `theta=500000` full-32K) and `32d` holographic `PPM*` multi-scale discounted EMA context (`gamma in {0.0, 0.50, 0.80, 0.94}`) + `<eos>`-isolated `1-hop KeyShift` (`t-1`) + sub-token `AtomBridge` + rank-4 `LexSym` grammatical equivalence + `log(1 + len)` `SSMax` temperature scaling.
3. **Un-Normed 8-Bank `DenseVE(x0)` (`holo_vsconv_mode = "none_raw"`, `bypass_mode = "none"`) — Isolated Across 9 Orthogonal Unseen-Repo Arms**:
   - 8 shared `[1024, 1024]` value-embedding banks (`l % 8`) gated by `2 * sigmoid(ve_gate(x[:, :32]))` inject clean token-identity signal directly into `16:16` MVA `V = W_v(h) + g_ve * W_ve(x0)` without `unweighted_rms_norm_f32` magnitude destruction, without 4-tap `v_sconv` multi-token value smearing, and without post-attention `IsoCTW` residual dilution (`0` `static_sconv` launches/step).
4. **Zero-Muon-Pad `24L x 1p` (`D=1024, I=2560`, `ckpt=0`) + `[0, 23]` Asymmetric Logit Softcap + `prop15` Window Selection + Aligned `wsd_decay = 0.22`**:
   - Muon 2D shape buckets `{(1024, 1024): 128, (16, 1024): 24, (1024, 2560): 72}` yield **`0 / 323,354,624` (`0.0000%`)** 8-rank ZeRO-1 padding (`48.38 GiB` peak HBM at `ckpt=0`, validated in `nanotb/413`).
   - Adds `[0, 23]` asymmetric logit softcap (`sr-52` `nanotb/401`, `-0.0080` BPB), `prop15` `<tool_args>`-proportional golden-ratio stratified window selection (`sr-22` `nanotb/407`, `-0.0033` BPB), `res0_rel = 0.12`, and `wsd_decay = 0.22` (`stable_end = 0.78`, aligned with `extra_anneal_end = 0.76`, `ema_start = 0.79`, `swa_start = 0.80`).
   - Integrates fleet hardening fixes for Cause N1 (`train_dir` auto-resolution + guarded CUDA preflight without asymmetric barrier), Cause N3 (`uncompiled_blocks()` during variable-length eval -> `0` Inductor recompiles), and Cause N4 (forced per-`(uid, pid, rank)` `/tmp` `TMPDIR` + Triton/Inductor caches).

## Gate 2 Orthogonal Unseen-Repo `/data/train` Ablation Suite (`0` `/data/dev` Reads; 76 Train Repos vs 37 Unseen Val Repos)

| Arm | Key Factor Change | `seed=101` Total BPB | `seed=101` Copy BPB | Delta vs `C0_gqa` (`s101`) |
|---|---|---:|---:|---:|
| `C0_gqa` | `4:1` FA3-RoPE GQA + `ArgsOnly-LSE0` (uncapped) | `1.48095` | `2.47330` | `0.00000` |
| `C1_sc` | `+ [0, 23]` asymmetric logit softcap | `1.47727` | `2.42464` | `-0.00368` |
| `H0_mva` | `4:4` FA3-RoPE MVA + `[0, 23]` softcap | `1.47492` | `2.40654` | `-0.00603` |
| `H1_riso` | `Holo-PPM*-32` + `none_raw` + `isoctw` | `1.48188` | `2.44333` | `+0.00093` |
| `H1_klo` | `Holo-PPM*-32` + `k_sconv_lo` + `static_norm` + `isoctw` | `1.46931` | `2.41835` | `-0.01164` |
| `H1_full` | `Holo-PPM*-32` + `static_norm` + `isoctw` | `1.46362` | `2.41058` | `-0.01733` |
| `H1_sraw` | `Holo-PPM*-32` + `static_raw` + `none` | `1.44108` | `2.39796` | `-0.03987` |
| `H1_rnope` | `Holo-PPM*-32` + `full_pos_mode="nope"` + `none_raw` + `none` | `1.43875` | `2.38555` | `-0.04220` |
| **`H1_raw` (`exp10`)** | **`Holo-PPM*-32` + `full_pos_mode="rope"` + `none_raw` + `none`** | **`1.43149`** | **`2.36954`** | **`-0.04946`** |

*(2-seed `seed=202` replication table appended upon completion of `ablate_holo_inkling_part2.py`.)*

## Gate 3 Local Preflight Verification
- `390,891,289` total params (`323,782,425` non-emb), `full_layers = [3, 9, 15, 21]`, `ShardedInklingMuonH(world=8)` padding = `0 / 323,354,624` (`0.0000%`), FP32 `(16, 1024)` `sink_proj` bucket verified, `CONFIG == train.py CLI` (`DIFFS == {}`).
- Standalone `/tmp` `spec_from_file_location('x', 'model.py')` PASS (`0` `sys.modules` usage, `0` `/data/dev` occurrences across all `.py` files).
- `1/tau*` exact `inv_temp` fold invariance under `[0, 23]` softcap `< 2e-6`, `prop15` stratified window selection (`dense_hits = 152/200`), 8-rank (`WORLD_SIZE = 8`) Gloo DDP `train.py` + `nanotb.score --stateless` PASS (`causal_check <= 1e-3`, `stateless_check <= 1e-3`).
