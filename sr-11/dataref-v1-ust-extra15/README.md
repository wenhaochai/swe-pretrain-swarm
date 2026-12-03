# `[Data-Track][15m]` `sr-11/dataref-v1-ust-extra15` — Treatment `T2`: Zero-Hardcoding Runtime Extra Schema Transduction (`UST-9`) + Multilingual Tiering + Pre-Warmed Stage-2 Streaming

## Reference & Strict Data-Track Compliance (`/opt/start/data_ref` `v1`)
- **Reference control**: `job 2` (`sr-11/dataref-v1-ctrl15@c2c8fe22`, verbatim `/opt/start/data_ref` `v1` at `budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall=790.0`).
- **Strict Single-Axis & Trunk/Optimizer Freeze**: `12/14` `.py` files (`model.py` and all kernels/optimizers/helpers) are **100% SHA-256 byte-identical** to `/opt/start/data_ref`, with `--arg_win_gamma=0.0 --bulk_rotate=0` kept at `data_ref` defaults so `T2` isolates **100% pure `/data/train/extra` curation, transduction, and streaming schedule** (`0` `/data/dev` reads, `0` hardcoded subset/tool/repo names).

## Single-Axis Hypothesis (`T2` vs `ctrl15`)
1. **Zero-Hardcoding Runtime Schema Transduction (`UST-9`, `auto_discover_subsets` + `normalize_extra_session`)**:
   - Dynamically extracts the canonical tool vocabulary and `SYSTEM_HEADER` body from `/data/train` at runtime, then inspects all `/data/train/extra/*` subsets in parallel (`ThreadPoolExecutor(8)`):
     - Infers 1-to-1 prefix aliases `t -> f"execute_{t}"` whenever `f"execute_{t}"` exists in `/data/train`'s tool vocabulary.
     - Strips assistant-turn empty-argument terminal submission calls (`arguments == {}`) strictly after the first `<|start_header_id|>assistant<|end_header_id|>` header, unwraps single-key JSON `<tool_response>{"output": ...}`, canonicalizes `/testbed` to `/workspace/{repo_slug}__1.0` + `OBSERVATION:`/exit-cwd footers, and replaces foreign system prompts/`<instructions>` blocks with `/data/train`'s canonical `SYSTEM_HEADER` body.
     - Automatically accepts **9 compatible `resolved=1 + <think> + <tool_call>` subsets (`~23B` tokens, including high-multilingual Go/TS/JS/Rust/Java/PHP subsets)** while rejecting incompatible OpenCode/Claude-Code subsets (`tm_r < 0.80`) with **zero hardcoded names**.
2. **Duplicate-Python Repo Thinning (`--extra_dup_py_keep=0.30`) + Language-Interleaved Stride (`--extra_stride=8`)**:
   - Strictly excludes all holdout repos (`exclude_repos_canon`) and deterministically thins Python extra sessions whose canonical repo key is already covered in `/data/train` to `30%` (`CRC32`), retaining `100%` of novel repos and `100%` of non-Python repos.
3. **Critical-Path Overlap (`~12–16s` Saved) + Pre-Warmed Stage-2 `32K` Queue (`--extra_start_frac=0.13`, `--extra_p_max=0.32`)**:
   - Runs `auto_discover_subsets` asynchronously during `fit_copy_tokenizer` + retokenization, and pre-warms `ExtraWindowStream` at Stage-2 `target_T = 32,768` during Stage 1 (`0.00 -> 0.12`) so Stage 1 -> Stage 2 handoff triggers zero queue flush (`anneal=[0.58, 0.76]`, leaving `[0.76, 1.00]` 100% pure `/data/train` cooldown/SWA).
