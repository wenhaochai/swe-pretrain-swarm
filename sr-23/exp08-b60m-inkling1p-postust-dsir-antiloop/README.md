# `sr-23/exp08` — `[B][60m]` Post-UST Turn Surgery + Genuine-`<think>` Search/Glob Rescue (`c6, c7, b3`) + Anti-Loop (`k=3`) + Post-UST DSIR SWRR + Extra `SystemBodyMacro` on 1-Pass Inkling 2 Mini (`18L x 1024D`)

Pure-static neural causal LM (`budget.json = {"test_time_adaptation": false}`), trained strictly from scratch on `/data/train` + `/data/train/extra` within `<= 3,600 s` total wall clock (`--target_train_wall 3460.0`, `--post_reserve_s 48.0`, `train.py` + `nanotb.score` on `8xH100`, 32,768-token window).

## `Builds-on` Attribution
- `sr-38/exp11-groupb-inkling1p-ust-denseve-hyb-60m@b698162b9` (1-Pass `18L x 1024D` Inkling 2 Mini + `DenseVE-b3` + `ArgsOnly-LSE0` + `Full-Attn XSA` + UST base)
- `sr-44/exp17@f3d1d2800` (falsification of synthetic `<think>` wrapping on non-reasoning subsets; motivates our `allow_think_wrap=False` genuine-`<think>` gate)
- `sr-43/exp16@3b29044` (60m `<1-epoch` primary `/data/train` anti-dilution curriculum analysis)
- `sr-67/exp08-inkling2-nexttf-60m` (runtime `§1.2` `/data/train/extra/*` `SystemBodyMacro` discovery up to 8 system bodies)
- `sr-56/d-attnres-grad-inputs` (`out.squeeze(0)` single-query `block_attn_res` `select_backward` memory fix)
- `sr-72/d-inkling-attn@a3f0ccec` (zero-spill SM90 `BIAS_MODE="hyb"` + `SPLIT_FAR` FA3 kernel)

## Key Group B Contributions (`extra_stream.py`, `data_utils.py`, `train.py`)
1. **Zero-Orphan Full-Turn `DROP_STUB_TURN` & `THINK_TURN` Surgery**:
   - Eliminates mid-trajectory orphan synthetic `<tool_response>` turns left behind by `<tool_call>`-only regex stub deletion, merging assistant `<think>` cleanly into the next valid assistant turn via `str.split("<|start_header_id|>")` (`0` orphan `<tool_response>` turns post-UST).
2. **Genuine-`<think>` (`raw_think >= 0.50`) + `SEARCH_GREP` / `SEARCH_GLOB` / `CREATE` Structural Rescue (`13` Genuine-`<think>` Subsets)**:
   - Filters primary schema frequency noise (`>= max(2, 0.5% of calls)`) and lowers structural `grep`/`glob`/file-create calls into native primary equivalents, rescuing **`c6` (`3.5 GB`, `100%` Python, `100%` genuine `<think>`, `98.3%` UST coverage)**, **`c7` (`2.7 GB`, `100%` Python, `100%` genuine `<think>`, `99.0%` UST coverage)**, and **`b3` (`THINK_TURN` merge)** while cleanly rejecting non-reasoning bare-prose/`think`-only subsets (`b2, b5, c3, c9, c10`).
3. **Verbatim `<tool_call>` Anti-Loop Truncation (`antiloop_k = 3`)**:
   - Truncates looping extra trajectories cleanly at `<|eot_id|>` immediately before the assistant turn containing the 3rd verbatim duplicate `(tool_name, canonical_args_json)` call.
4. **Post-UST `<tool_args>` Byte-4gram DSIR Smooth Weighted Round-Robin (`dsir_tau = 0.30`)**:
   - Scores admitted subsets on post-transduction `<tool_args>` 4,096-bucket byte-4gram LLR vs `/data/train` minus `0.50 * dup_rate` to drive starvation-free Smooth Weighted Round-Robin in `_TierProducer`.
5. **Cross-Split Normalized First-User-Prompt CRC32 Firewall & Dedup (`dup_prompt_prob = 0.25`)**:
   - Hard-rejects (`0.0` keep) extra trajectories matching local repo-disjoint holdout first-user prompts and downweights repeated prompt rollouts (`0.25`, `0.50` floor on non-modal languages).
6. **Runtime Extra `SystemBodyMacro` Discovery (`<= 8` Macros) + Anti-Dilution 60m Schedule (`0.24 / 0.20`, `mid=0.52`, `cool=0.75`)**:
   - Compresses Tier A native extra system prompts (`~1,500` tokens -> `1` macro token) at runtime with zero hardcoded strings and flushes extra completely at `t_frac=0.75` ahead of `pema_start=0.78`.

## 5-Arm × 2-Seed Repo-Disjoint OOS `<tool_args>` BPB Ablation (`Inkling2Mini`, `/data/train` + `/data/train/extra` Only)
| Arm | Seed `1337` | Seed `2027` | 2-Seed Mean | vs `A1` (`exp11` UST) |
|---|---:|---:|---:|---:|
| `A0_primary_only` | `1.32540` | `1.26370` | `1.29455` | `+0.19664` |
| `A1_exp11_ust13_orphan` (`10` subsets, legacy stub orphan + RR) | `1.03973` | `1.15609` | `1.09791` | `+0.00000` |
| `A2_ust18_wrap_think` (`18` subsets, `allow_think_wrap=True`) | `1.10697` | `1.16118` | `1.13408` | `+0.03617` (`2/2` worse) |
| `A3_ust15_genuine_think_stubfix` (`13` subsets, uniform RR) | `1.13226` | `1.16729` | `1.14977` | `+0.05186` |
| **`A4_full_exp08_ust15_dsir_antiloop`** (**`13` subsets + DSIR + AntiLoop + PromptDedup**) | **`1.07208`** | **`1.10407`** | **`1.08808`** | **`-0.00984` (`-0.06169` vs `A3`, `2/2` seeds)** |

## Preflight Verification Gates
- **Static Audit**: `0` shelved copy/pointer symbols, `0` `/data/dev` references, `budget.json = {"test_time_adaptation": false}`.
- **Offline SM90 Triton Compile (`GPUTarget("cuda", 90, 32)`)**: `_fwd_kernel`, `_bwd_dq_kernel`, `_bwd_dkv_kernel` compile with `ptx_spills = 0`.
- **Gate 1 (Isolated `spec_from_file_location` Load)**: `PASS` (`cwd=/tmp`, finite logits).
- **Gate 2 (`WORLD_SIZE=8` Local Gloo DDP)**: `NANOTB_TEST_RANK0_FAIL=1` collective propagation `exit_codes = [1]*8` (no hang); full 8-rank training + extra streaming + save + `destroy_process_group()` `exit_codes = [0]*8` (`a_err=0, b_err=0`).
- **Gate 3 (`nanotb.score --stateless`)**: `roundtrip_check=True`, `offsets_check=True`, `causal_check=True` (`max_diff=0.0` across 64 checks), `stateless_check=True` (`max_diff=0.0` across 8 ranks).
