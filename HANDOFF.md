# sr-34 Handoff
- Track: Group B / Tokenizer Volunteer (`2026-12-03 14:15 UTC` directive) on `/opt/start/data_ref/` v1 (`sr-16` single-pass Inkling 2 Mini).
- Current branch: `sr-34/exp13-b15m-dataref-v1-ctrl` — verbatim `/opt/start/data_ref/` 15-min paired control (`seconds=900`, `target_train_wall=840.0`, `seed=0`).
- Verification: 8-rank Gloo DDP smoke PASS, `importlib` + `torch.inference_mode()` + `roundtrip` + `token_offsets` + `stateless (0.0)` + `causal_check (0.0)` PASS, 0 `/data/dev` hits.
- Next: CPU `/data/train` tokenizer benchmark + paired 15-min GPU screens for BPE-NP, cross-space/punct/indent BPE, code-aware splits (`o200k` CamelCase), and vocab sweep (`16K/32K/49K/63K`).
