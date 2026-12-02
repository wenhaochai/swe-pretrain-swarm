# Group-B Unified Data Engine (`groupb_data_engine.py`)

Drop-in, pure-static, `README.md §1.2`-compliant data curation, normalization, role-tagging, and streaming engine prepared per the `14:30 UTC` / `15:10 UTC` / `15:40 UTC` directives for both current `Inkling 2 Mini` (`loop_num_passes = 1`) trunks and the upcoming frozen reference trunk (`/opt/start/inkling_ref/`).

## Key Features & Bugfixes Included
1. **Dual-Tokenizer Support (`UniversalTokenizerAdapter` + `UniversalToolArgsTagger`)**:
   - Works out-of-the-box with **both** `CopyTikTok` (`V <= 65,535`, `np.uint16`, `SystemBodyMacro`) and stock HuggingFace `Tokenizer` (`V = 128,256` Marin/Llama-3 in `/opt/start/arch/inkling_2_mini/`, `np.uint32`).
   - Uses a `24`-bit shift (`(canon_ids[:-1] << 24) | canon_ids[1:]` in `int64`) instead of `<< 16`, preventing bigram hash collisions above `V = 65,535` while maintaining `0`-token parity diff vs `CopyTikTok`'s native tagger.
2. **Zero-Hardcoding `< 1.3 s` Target Profiling + 20-Subset Discovery (`profile_target_corpus`, `discover_extra_subsets_ddp`)**:
   - Discovers target `sys_prompt` (`8,049` chars, single `\n` header `<|start_header_id|>system<|end_header_id|>\n`), tool names, `/workspace/<org>__<repo>__<ver>` convention, native truncation marker (`[... Observation truncated due to length ...]`), and bash 4-gram KL distribution at runtime.
3. **Complete Deterministic Normalization (`normalize_extra_session`)**:
   - **`ExtraANorm`**: swaps system body -> target `sys_prompt` (`SystemBodyMacro` 1-token hit), rewrites `/workspace/<repo>` -> `/workspace/<org>__<repo>__1.0`, and masks empty `{}` `finish` arguments (`cat = 0 -> +10 = 10`, `lut[10] = 0.0`).
   - **`OpenHandsBashNorm`**: unwraps **both** `{"returncode", "output"}` **and** truncated `{"returncode", "output_head", "output_tail", "elided_chars"}` (`~42.5%` of long shell outputs) using the target corpus's runtime-discovered truncation marker, maps `"bash" -> "execute_bash"`, `/testbed -> /workspace/<org>__<repo>__1.0`, and strips synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` turns.
   - **`OpenHandsNorm`**: strips `OBSERVATION:\n` prefixes and aligns tool names, paths, and system prompt.
4. **FA3-Safe Packing + `RNPM` Repo-Novelty Priority + `TM-SARS` + `Res1-Target-Cooldown` + `CtxFloor(0.35)`**:
   - Accepts `100%` of `R0` (brand-new unseen repos) + `100%` of `R1` (rescued `res0`-only multilingual repos) to EOF while applying EOF-uniform `CRC32` thinning (`r2_keep_prob = 0.22`) + user-prompt hash deduplication to `R2` (`already_res1`).
   - Replaces dense `ids[pos:] = eos_id` tail padding with `_pad_tail_2048` (`n_eos <= ~20` per 32K window, avoiding FA3/Inkling `cu_seqlens` blowup) and applies `ctx_warmup = 128` + `orphan_damp` on cropped `off > 0` windows.
   - Provides `scan_train_metadata_exact` (`48,035/48,035` zero-allocation header scan), `compute_tmsars_doc_weights`, `compute_curriculum_schedule` (`[0.58, 0.76]` anneal to pure `resolved=1`-enriched target), `build_20cat_weight_lut`, and `is_ctx_floor_category_mask`.

## Quick Verification
```bash
python3 sr-41/groupb-data-engine-v1/verify_engine.py --data /data/train
```
