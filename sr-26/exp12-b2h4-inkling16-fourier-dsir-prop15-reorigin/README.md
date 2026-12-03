# `sr-26/exp12-b2h4-inkling16-fourier-dsir-prop15-reorigin`

Group B (`sr-26`) 2.4-hour fast-lane (`total_seconds <= 9,000 s`, `priority = 31`, `target_train_wall = 8430.0 s`) pure-static single-trunk **Unlooped `16L x 1` `Inkling 2 Mini`** (`D = 1024, loop_num_passes = 1`, `3:1` boundary-aligned Full-32K at `[L3, L7, L11, L15]` after `BlockAttnRes(block = 4, ar_reset_boundary = True)`) + All-16-Layer Orthonormal DCT-II Split-Band FlashAttention-3 (`inkling_attn_fourier`, `near = 64, freqs = 32`) + `SublayerScale(2.0, 0.5)` + `<eos>`-Isolated `SmearGate` + `Canon-D` + `Canon-AC` (`inkling_static_sconv`) + `HydraLexicalMemory(8192, source0 = True)` + Pre-Tokenizer `OpenHandsBashNorm` 7-Subset `Extra-DSIR` (`52,657` `resolved = 1` OpenHands `<think>` sessions) + Dual `prop15` Arg-Dense Windowing + Linear `wsd_decay = 0.78` + `Sphere-SWA` / `SWA-Wide` / Re-Origined `Power-EMA` (`test_time_adaptation = false`, `0.000 s` eval overhead, `0` dev-split reads).

Builds on:
- `sr-03/exp08-a60m-inkling2-unloop18-fourier-fa3-boundfull@7a152b26` (`nanotb/399`, `0.14028` in `3,552.5 s`: All-Layer DCT-II Split-Band FA3 + `SublayerScale(2.0, 0.5)` + `SmearGate` + `ar_reset_boundary = True` + `wsd_decay = 0.78`)
- `sr-16/exp09-a60m-inkling2-unloop16-ratio41-fourier-subscale@c549d80e` (`nanotb/415`, `0.14274` in `3,540.3 s`: `16L` `[L3, L7, L11, L15]` `3:1` Full-32K + `0%` WS=8 ZeRO-1 Muon padding waste)
- `sr-72/d-inkling-fourier@f8a32998`, `sr-71/d-inkling-attnres@e3821f79`, `sr-71/d-inkling-sconv@b18446e6`

---

## Pre-Submission Verification & 3-Seed Unseen-Repo `/data/train` Ablation (`0` Dev-Split Access)

### 1. `16L [L3, L7, L11, L15] blk=4` vs `18L [L3, L9, L15] blk=3` Iso-Wall 3-Seed Unseen-Repo `<tool_args>` BPB
Trained from scratch on `66` repo-disjoint `/data/train` sessions (`51` repos, `V = 4,096`), evaluated on `72` unseen-repo `<tool_args>` windows (`0` dev-split reads):

| Arm | Trunk | `s42` | `s43` | `s44` | Mean Unseen `<tool_args>` BPB | Delta vs `A0` |
|---|---|---:|---:|---:|---:|---:|
| `A0_399_18Lratio_unif` | `18L` (`5:1` `[L3,L9,L15]`, `blk=3`) | `1.37625` | `1.33957` | `1.37732` | `1.36438` | `+0.00000` |
| **`A1_415_16Lratio_isowall`** | **`16L` (`3:1` `[L3,L7,L11,L15]`, `blk=4`, `+12.5%` steps)** | **`1.29504`** | **`1.34018`** | **`1.34476`** | **`1.32666`** | **`-0.03772`** |

At `WS = 8`, `16L` (`4` Full-32K + `12` SWA-1024 layers) makes every 2D Muon group (`48` Q/O/Gate/Up/Down, `32` K/V, `16` Rel/Sink, `8` Full-SConv) an **exact multiple of `8`** (`0%` padded NS5 waste vs `18L`'s `54 -> 56` and `18 -> 24` padding) while placing `4` global-32K attention hops at `BlockAttnRes(block=4)` boundaries `[L3, L7, L11, L15]` (`NB = 5 <= 10`).

### 2. Zero-Hardcoding `OpenHandsBashNorm` + Call-Only `<tool_call>` Discovery (`dsir_extra.py`)
- Profiles `--data/train` dynamically over `131,072`-char trajectory spans using strict `<tool_call>\s*\{\s*"name"\s*:\s*"([A-Za-z0-9_.\-]+)"` call signatures (preventing false tool-name matches inside `package.json` stdout), discovering `known_tools` and `core_tools` (`prob >= 0.50`) with zero hardcoded tool or subset strings (`/task/README.md §1.2`).
- Dynamically aligns container mount roots (`c_src > max(2, 4 * c_dst)`) and `_`-subtoken + argument-key subset tool aliases (`100%` JSON formatting preserved), admitting all **7** OpenHands `<think>` `extra/` subsets (`b4, b1, b3, c12, c11, c8, a`; `52,657` `resolved = 1` trajectories) and rejecting all **13** foreign-harness/non-`<think>` subsets.
- Runs `probe_extra_dsir_plan` **before** `fit_copy_tokenizer` so post-normalized `extra/` system prompts (`c8 + c11 + c12`) compress into `1` `SystemBodyMacro` token (`~22M` tokens saved).

### 3. Dual `prop15` Arg-Dense Windowing + Proven `wsd_decay = 0.78` + Multi-Horizon Weight Averaging
- Weights windows within `> T` trajectories by `n_args(w) + 0.15 * mean_w(n_args)` (`GROUP_B.md §2.2`) via Golden-Ratio low-discrepancy CDF inversion on primary (`<= 1` window/doc/epoch) and weighted sampling without replacement on `ExtraDSIRPool` (`2,800` docs/rank = `22,400` rank-disjoint `resolved = 1` docs, `<= 2` windows/doc, `extra_p_max = 0.50` annealing to `0%` over `[0.56, 0.78]`).
- Preserves linear `wsd_decay = 0.78` + `ar_reset_boundary = True` (`DEAD_ENDS.md §1`) and evaluates `Sphere-SWA` (`[0.78, 1.00]`), `SWA-Wide` (`[0.52, 1.00]`), and cooldown-reorigined `Power-EMA` (`pema_reorigin = 1, gamma = 2.20`) across `alphas = (0.50, 0.75, 1.00)` on `48` unseen-repo validation trajectories inside the training clock.

### 4. Fused Pre-MLP Token-Identity Anchor (`x0_mlp_gate = 0.08`) + `torch.inference_mode()` Scorer Hardening
- 2-seed repo-disjoint `/data/train` CRN single-factor ablation (`49` unseen-repo `<tool_args>` windows, `0` dev-split reads):
  - `C0_none` (`lexmix_mode = "none", use_x0_mlp = False`): mean `1.18820` (`[1.18272, 1.19368]`)
  - `C1_lexmix_x0` (`lexmix_mode = "boundary8", source = "x0"`): mean `1.19064` (`+0.00244`, rejected)
  - `C2_lexmix_hydra` (`lexmix_mode = "boundary8", source = "x0_hydra"`): mean `1.18792` (`-0.00028`, rejected)
  - **`C3_x0_mlp_anchor` (`use_x0_mlp = True, x0_mlp_init = 0.08`)**: **mean `1.17960` (`-0.00860` BPB, `2/2` seeds: `[1.18045, 1.17875]`)**; adds `16` FP32 scalars (`64` bytes) in `ShardedInklingMuonH`'s `3.0x` fast Adam scalar group (`wd = 0.0`) with `100%` `WS = 8` Muon bucket divisibility preserved (`48, 48, 40, 48`).
- Hardened `model.py` (`_get_head_t`, `logits`) and all 5 Triton/`torch.library` custom ops (`inkling_attnres`, `inkling_attn_fourier`, `inkling_split_band_attn`, `inkling_sconv`, `inkling_static_sconv`) for `torch.inference_mode()` (`2026-12-03 13:10 UTC` mandate) + `importlib.util.spec_from_file_location`.
