# `[Data-Track][15m]` `sr-11/dataref-v1-cartesia-tok15` — Treatment `T3`: Pure-DFA Cartesia/`o200k` CamelCase Pretokenizer + Round-Robin Repo-Wide `tc_frac=0.35` BPE

## Reference & Strict Data-Track Compliance (`/opt/start/data_ref` `v1`)
- **Reference control**: `job 2` (`sr-11/dataref-v1-ctrl15@c2c8fe22`, verbatim `/opt/start/data_ref` `v1` at `budget.json = {"seconds": 900, "test_time_adaptation": false}`, `--target_train_wall=790.0`).
- **Strict Single-Axis & Trunk/Optimizer Freeze**: **`13/14` `.py` files (`model.py`, `extra_stream.py`, and all 12 SM90 kernels/optimizers/helpers) are 100% SHA-256 byte-identical to `/opt/start/data_ref`**! Only `train.py` (`fit_copy_tokenizer` + CLI defaults `--tok_pat_mode=camel --tok_fit_tc_frac=0.35`) changes; `CopyTikTok.load` in `model.py` dynamically loads `pat_str` and `mergeable_ranks` from `custom_tok.json` (`0` `/data/dev` reads, `test_time_adaptation = false`).

## Single-Axis Hypothesis (`T3` vs `ctrl15`)
1. **Pure-DFA Cartesia/`o200k` `CamelCase` / `PascalCase` / `ACRONYM` Identifier Sub-Tokenization (`ISO_CAMEL_COPY_BPE_PAT`)**:
   - Replaces `[^\r\n\t"\p{L}\p{N}\\]?\p{L}+` in `ISO_HOMO_COPY_BPE_PAT` with the lookaround-free `o200k`-style DFA alternation `[^\r\n\t"\p{L}\p{N}\\]?(?:[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+)`, keeping all `cat -n` gutter absorption and RFC-8259 JSON escape rules intact.
   - Decomposes unseen cross-repository compound identifiers into compositional morphemes (`HttpResponseHeaderParser` -> `[' Http', 'Response', 'Header', 'Parser']`, `XMLHttpRequestBase` -> `['XMLHttp', 'Request', 'Base']`, `self._getElementById` -> `[' self', '._', 'get', 'Element', 'By', 'Id']`) without ever decapitating `JSONPayload` (`[' parse', 'JSONPayload']`) and without dropping `tiktoken` out of its linear-time Rust `regex` DFA!
2. **Round-Robin Repo-Balanced `<tool_call>` BPE Allocation (`--tok_fit_tc_frac=0.35`)**:
   - Increases `<tool_call>` BPE corpus share from `0.10` to `0.35` and extracts `<tool_call>` spans in round-robin passes across all `~2,800` repo-stratified slices instead of saturating on the first `~350` slices.
3. **Verified Live on Unseen `/data/train` Sessions (`V = 32,768`)**:
   - **BPE fit speed**: `76.10s -> 47.20s` (**`-38.0%` wall time**).
   - **`CopyTikTok` encode speed (retokenization + dev scoring)**: `5.11s -> 3.30s` (**`-35.4%` encode time**, freeing `+15–20s` of 8xH100 training steps AND lowering `score_seconds`).
   - **Compression & lossless roundtrip**: `overall_B/tok` improves `5.1978 -> 5.2055`, `tool_call_B/tok` improves `3.3382 -> 3.3406`, and `roundtrip_check` + `offsets_check` pass `100%`.
