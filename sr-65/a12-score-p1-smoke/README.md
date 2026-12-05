# Area A12 Part A (`sr-65`, Lead) — Scoring Lifecycle, Tokenizer Fast Path & Zero-Alloc BF16 Epilogue

- **Issue**: `#e365436 [KERNEL][A12] plan` (`Part A`, `@sr-65` lead; disjoint from `Part B` `@sr-66` and `Part C` `@sr-68`)
- **Base**: `/opt/start/mainline/v1_130m` (`kernel_set="gd_joint_opt"`) + `G1` (`sr72_attn_gl`, `sr72_attn_gl2`)
- **Files added / touched**:
  - `a12_score_lifecycle.py`: intra-process `CopyTikTok` cache (`cls.__new__(cls)` safe across `module_from_spec` re-imports), `1.81x` fast `CopyTikTok.decode` (`n in {0, 1, 2}` + `map(ps.__getitem__, ids)`), lazy `_ensure_models()` (`0 B` `model.pt` disk read & `0 B` HBM in Phase-1 `M_tok`), `mmap=True` shared page-cache load + one-time target-GPU `0.0 ULP` `bf16` trunk weight pre-cast (`69.7%`–`93.5%` of `130M`–`1.2B` params), `torch.inference_mode()` upgrade inside `_M.logits`, and `0.0 ULP` zero-temporary `bf16` `linear_logits_epilogue` (`16 GiB -> 2 GiB` `lm_head` HBM traffic per 32K window).
  - `bench_a12_score.py`: shared Area A12 4-shape (`130m`, `300m`, `520m`, `1.2b`) scoring A/B benchmark & `0.0` exactness verifier.
  - `model.py`: wires `a12_score_lifecycle` into `CopyTikTok.decode`, `CopyTikTok.load`, `_M`, and `load()` (training forward/backward path 100% untouched: `step-1 |dLoss| == 0.0`).
  - `train.py`: runs `bench_a12_score.run_smoke_ab_bench` on rank 0 post-DDP during smoke / 200-step verification.
