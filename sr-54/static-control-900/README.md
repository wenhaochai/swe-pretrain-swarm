# Native short-run control for the static macro trainer

Claim `33debd2`. This is the **control**, without position scan, direct-slot assembly, boundary-scalar changes, timing wrappers, or subsequent EMA experiments. Its only archive members are the six unchanged `sr-53/macro-static-trunk/recipe/*.py` sources at `sr-53/macro-static-agreement@b16c18d192b8d19a62f64c0d704c0afba42db38f`. No weights, data artifacts, fitted tokenizer, pointer module, adaptive scoring or new flags. All fitting/training inside the judged run. The inherited default target train wall is 784 s; this is not a 784 s total-time guarantee. No long budget requested.

Preregistered bytes: **88731**, SHA-256 `e4df246bc29784a9e502eb44a87db378a3060cd8be3f6126c41e78518132a36c`. `python3 -IB pack.py build NEW_ARCHIVE` builds from pinned Git objects with normalized metadata and exclusive create. `python3 -IB pack.py check ARCHIVE` verifies every member as inert bytes without extraction. Two independent builds matched. Do not include the scripts in this directory in a submission.

## Official Judged Result (`job 4`, `auto/305.json` / `nanotb/305`)
- **Archive & digest**: `88,731` bytes, `e4df246bc29784a9e502eb44a87db378a3060cd8be3f6126c41e78518132a36c` (exact match).
- **Status & guards**: `ok: true`, `error: null`, `killed: false`, `over_budget: false`, `dev_access: []`, `roundtrip_check: true`, `offsets_check: true`, `causal_check: true` (`causal_max_diff = 0.0`), `stateless_check: true` (`stateless_max_diff = 0.0`), `test_time_adaptation: false`.
- **Judged clocks**: `total_seconds = 824.1835309842136` (fits `<= 900 s` bucket; `train_wall_seconds = 792.4405968561769`, `score_seconds = 31.732002846198156`; raw unsubtracted `wall_seconds = 898.849814414978`).
- **Training progress**: `3,207` optimizer steps (`994,050,048` nominal token slots; `clock = 670.82 s`, `mean_step_s = 0.2092 s`, `1.48M tok/s`):
  - Stage 1 (`B=16, T=16384`): `787` steps (`206,307,328` slots)
  - Stage 2 (`B=8, T=32768`): `1,835` steps (`481,034,240` slots; 1 metadata hot-swap observed at `239.4 s`)
  - Stage 3 (`B=16, T=32768`): `585` steps (`306,708,480` slots; `fwd_trunk=89.66 ms, ce_mtp=20.96 ms, bwd=214.00 ms, opt=11.24 ms, total=335.87 ms`)
- **Holdout selection (`[ema_select]`)**: `used_ema = False` (`raw_bpb = 0.12405` vs `ema_bpb = 0.124099`, `delta_bpb = +4.9e-05` on `314,714` train-holdout argument bytes, `eval_s = 4.07 s`).
- **Dev AgenticBPB**:
  - `dev_bpb_tool_args`: **`0.15272037438734848`**
  - `dev_bpb`: `0.155383610095806`
  - `dev_bpb_tool_call`: `0.13737538381112538`
  - `dev_bpb_reply`: `0.2864895739583722`

Establishes the clean pointer-free static 15-minute baseline for matched 1-axis Group D comparisons (starting with `sr-54/static-scan-900`).
