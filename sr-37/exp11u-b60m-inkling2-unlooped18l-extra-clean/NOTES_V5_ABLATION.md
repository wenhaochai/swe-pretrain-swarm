# Group B Phase-3 Portable Data Tooling (`extra_stream v5`) & 3-Seed Ablation (`sr-37`)

## 1. 9-Arm x 3-Seed Unseen-Repo OOS Ablation (1-Pass Inkling 2 Mini, 180 steps, `p_extra=0.50`, `/data/train` only)

| Arm | `unseen_args` BPB | std | vs `B0` | vs `B1` | Wins vs `B1` | `synth` | `copy` | `mem_gap` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `B0_primary_only` | `3.09494` | `0.03280` | `+0.00000` | `+0.04425` | `0/3` | `2.64235` | `3.44703` | `+1.30107` |
| `B1_ab4_res1` (`a, b1..b4`) | `3.05069` | `0.01557` | `-0.04425` | `+0.00000` | — | `2.76161` | `3.27557` | `+0.99428` |
| `B2_c1c2_raw` | `3.04840` | `0.04557` | `-0.04654` | `-0.00229` | `1/3` | `2.69422` | `3.32393` | `+1.02761` |
| `B3_c1c2_splitnorm_v2` | `3.08929` | `0.07156` | `-0.00565` | `+0.03860` | `1/3` | `2.73594` | `3.36417` | `+1.02115` |
| `B4_c6c7_splitnorm_v2` | `3.07821` | `0.02455` | `-0.01673` | `+0.02752` | `0/3` | `2.77588` | `3.31340` | `+0.99157` |
| **`B5_c81112_keep_rev`** | **`2.98734`** | **`0.00884`** | **`-0.10760`** | **`-0.06335`** | **`3/3`** | **`2.67323`** | **`3.23169`** | **`+0.96062`** |
| `B6_c81112_strip_rev` | `3.00364` | `0.01436` | `-0.09130` | `-0.04705` | `3/3` | `2.68381` | `3.25244` | `+0.97752` |
| **`B7_all13_v5_clean`** | **`3.02751`** | **`0.00887`** | **`-0.06743`** | **`-0.02318`** | **`3/3`** | **`2.69086`** | **`3.28940`** | **`+1.01347`** |
| `B8_all13_v5_pdlw` | `3.15203` | `0.11844` | `+0.05709` | `+0.10135` | `1/3` | `2.88070` | `3.36311` | `+0.97557` |

### Paired Single-Factor Verdicts (3/3 Seed Sign Tests)
1. **`B5_c81112_keep_rev` (#1 overall) vs `B1_ab4_res1`**: **`-0.06335` (`3/3` wins)**; live byte-level shard stats show `c8` has **`16.65%` `tool_args` density** vs `9.81%` on `a`, `10.64%` on `c1`, `10.48%` on `c6`, `13.26%` on `c4`.
2. **Post-submit review truncation (`B6_c81112_strip_rev` vs `B5_c81112_keep_rev`)**: **`+0.01630` worse (`0/3` wins)** — inspecting 100 real `c8` sessions revealed `100/100` contain a post-submit review loop holding **`1,061` real `bash` calls (`git diff`/`pytest`/`python -c`) and `51` `str_replace_editor` calls (`14/100` sessions making actual edits after first `submit`)**. Truncating it threw away high-density tool calls; default `strip_review_tail_tool` is now `""`.
3. **All-13 `extra_stream v5` clean (`B7` vs `B1` and `B7` vs `B0`)**: **`-0.02318` vs `B1` (`3/3` wins: `-0.03521, -0.02027, -0.01405`)** and **`-0.06743` vs `B0` (`3/3` wins)**, with `std = 0.00887` (half of `B1`).
4. **PDLW (`B8` vs `B7`)**: **`+0.12452` worse (`0/3` wins)** — cleanly falsified; keep `extra_cat_offset = 0`.
5. **Calibrated auto-weights in `extra_stream v5`**: `native` same-sys `1.00 / r2=1.00`, `schema_norm` (`c8/c11/c12`) `0.90 / r2=0.45`, `native` replaced-sys (`a/b1..b5`) `0.85 / r2=0.35`, `split_tool_norm` (`c1/c2/c6/c7`) `0.65 / r2=0.25`, `single_tool_norm` (`c4/c5`) `0.45 / r2=0.20` (all auto-discovered with zero hardcoded subset/tool/workspace literals).

## 2. Four Real Bugs Caught & Fixed (Portable to Any Phase-3 Trunk)

1. **CRITICAL SILENT ZERO-SHARD CRASH (`atomic_tagger.py`)**: `AtomicThinkMixin.__init__(self, tok)` did not forward `*args, **kwargs` to `ToolArgsTokenTagger.__init__`. Because `extra_stream.py` passed `mask_empty_args=True` inside subprocess workers launched with `stderr=subprocess.DEVNULL`, every worker died immediately with `TypeError: AtomicThinkMixin.__init__() got an unexpected keyword argument 'mask_empty_args'` -> **`0` extra shards mounted silently!**
   - **Fix**: Forward `*args, **kwargs` in `AtomicThinkMixin.__init__`, honor `getattr(self, "mask_empty_args", False)` in `tag_session_slice`, write worker stderr to `worker_{sub}.err` inside the temp shard dir, and log non-zero worker exits in `poll_new_shards()`.
2. **Workspace Root Tiebreak Bug on `c3/c4/c5` (`_detect_modal_ws_root`)**: Ranking candidate workspace roots purely by document frequency caused placeholder `/path` (1x per doc in user prompt template, 0x in tool blocks) to tie `/testbed` (100% doc freq, 165–304x inside `<tool_call>`/`<tool_response>`) and win by first-insertion order, rewriting `/path -> /workspace/...` while leaving `/testbed` untouched.
   - **Fix**: Rank candidates (filtered by `doc_freq >= 20%`) by `(tc_counts[r] > 0, tc_counts[r], tot_counts[r], doc_counts[r])` where `tc_counts` counts occurrences inside `<tool_call>`/`<tool_response>` blocks — 100% exact across all 21 subsets (`PRIMARY`, `a`, `b1..b5`, `c1..c12`, `d1..d2`) with >25x margin and zero hardcoded strings.
3. **Workspace Boundary Regex Leaks**: Old boundary lookahead missed `/testbed.`, `/testbed\n`, `/testbed'`, `/testbed?`. Replaced with `re.escape(src_ws_root) + r"(?![A-Za-z0-9_-])"` -> verified `0` unrewritten occurrences across `262K` sampled live-streamed tokens spanning all 4 modes.
4. **Antecedent-Consistent `cat=7 -> cat=6` Continuation Re-Tagging + 24-bit Bigram Hash**: Continuation windows (`sf > 0`) in both `ExtraShardPool` and primary `StageLoader` (`assemble_and_tag_bin_fast`) re-verify `cat=7` tokens against bigrams actually present earlier in the current window (`canon_ids[:-1] << 24 | canon_ids[1:]`, collision-free up to `V=16.7M`), demoting orphan `cat=7` copies whose antecedent fell outside the window back to `cat=6` (synthesis).

## 3. End-to-End Verification (`ALL PASSED`)
- Static/rule/§1.2 audit (`16` `.py` files, AST-clean, zero `/data/dev`, zero hardcoded literals, `budget.json == {"test_time_adaptation": false}`).
- Full CONFIG (`18L x 1024D`, `passes=1`, `308.74M` total / `241.63M` non-emb, `0` dead `MessageGates`) + `inkling_ckpt` zero-None-grad check: **PASS**.
- 2-rank Loopback DDP + post-extra PEMA/SWA + Judge `M.load` contract (`roundtrip=EXACT`, `offsets=EXACT`, `causal_max_diff=0.0`, `stateless_max_diff=0.0`): **PASS**.
- Live subprocess `ExtraShardStreamer` + `ExtraShardPool` across all 4 modes (`a, c1, c4, c6, c8`): all 5 subsets discovered in `2.70s`, `44` shards / `12.26M` tokens mounted in `30.4s`, `16` `T=16384` bins (`cat6=1067, cat7=19053, rem_/testbed=0`): **PASS**.
