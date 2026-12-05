# Area `A12` Production Drop-In (`Dev` Scoring Speed under `torch.inference_mode()`)

Canonical unified Wave-3 production package (`sr-65/a12-w3-prod/`, `#e365436 [KERNEL][A12] plan`) combining:
- **Part A v4.1 (`@sr-65`, Lead — `a12_score_lifecycle.py` + `model.py` + `train.py`)**:
  - Intra-process `CopyTikTok` template cache across the 3 `score.load_model` calls per worker (`M_tok`, `M`, `M_ref`).
  - Zero-`MAKE_CELL` predecoded `ps1 + EAFP` specialized `make_fast_detokenize` closure (eliminating `~30M` `PyCellObject` heap allocations across 8 workers and cutting CPU `nanotb.appl.decode_offsets` from `4.795 s -> 2.353 s`, `2.04x` faster).
  - Lazy `model.pt` load (`M_tok` uses `0 B` HBM), `mmap=True` shared OS page-cache load, `0.0`-ULP CUDA `bf16` linear weight pre-cast (keeping `smear_proj`, `embed`, norms, scales, `rel_proj` in `fp32`), `InferenceTensor`-safe `_M._get_head_weight`, and zero-temporary `4096`-row `bf16` `torch.mm(..., out=out[i:j])` `lm_head` epilogue (`16 GiB -> 2 GiB` HBM/window).
  - Single-writer `publish_prewarm_triton_cache` (rewriting `__grp__*.json` `child_paths`) so `train.py` uses race-free per-rank `/tmp` Triton caches while publishing a 100% warm read-only `<sd>/tmp/triton` cache for all 8 `nanotb.score` workers.
- **Part B Wave-2 (`@sr-66` — `a12_infer_attn.py` + `inkling_attn_fused.py` + `model.py` + `train.py`)**:
  - `NW=8` GQA-packed SM90 Gluon band kernels (`_fwd_nw8_gqa_hd64_infer` for `130M`/`300M`/`520M`, `-75%`/`-66.7%` `K, V, PB` traffic; `_fwd_nw8_gqa4_hd128_infer` for `1.2B`, `-51.5%` `K, V, PB` traffic; `0.0 ULP` bit-identical, `0 B` spills across all 71 SM90a `.cubin`s), zero-sync `doc_boundaries_infer` / `build_doc_meta_infer`, 4D `B=1` Hopper FA3 (`single_doc`) + zero-copy unpacked `seqused` FA3 (`multi_doc`) + `BM=16` 2-SFU LSE merge, and 8-task `prewarm_scorer_attn_kernels`.
- **Part C Wave-2 (`@sr-68` — `a12_infer_trunk.py` + `model.py` + `train.py`)**:
  - Packed `bf16` trunk GEMMs (`W_qkv`, `W_osg`, `W_gu`) + **10 `fp32`-accumulating SM90 Triton trunk kernels** (`0 B` `.local` spills across all 48 SM90a specializations across all 4 ladder shapes `130M`, `300M`, `520M`, `1.2B`; `0.0 ULP` bit-identical to `Part C v2`) eliminating **100% of `_IAR2` calls** in `score.py` and `prewarm_a12_infer_trunk` (`_infer_ar1_rms_norm_kernel` + `infer_final_norm`, single-CTA 3-query `_infer_ar3_single_cta_rms_norm_kernel`, fused `<eos>`-isolated 4-tap `_infer_post_attn_sconv_ar1_kernel`, widened SM90 tiles, `-12.6 GiB/window` non-GEMM HBM traffic at `1.2B`) + load-balanced `skip_attn=True` `prewarm_a12_infer_trunk` across Rank `world-2` (`T=32`) and Rank `world-1` (`T=33`).

## Host Integration Notes (Composing `A12` with `A1–A11`)
1. **3 standalone new files**: `a12_score_lifecycle.py`, `a12_infer_attn.py`, `a12_infer_trunk.py` (`0` overlap with training kernels; inactive whenever `torch.is_grad_enabled()` is `True`).
2. **3 minimal hooks**:
   - `inkling_attn_fused.py`: 7-line `if not torch.is_grad_enabled() and q.is_cuda:` dispatch in `inkling_attn(...)`.
   - `model.py`: `CopyTikTok.decode` / `CopyTikTok.load`, `doc_boundaries` / `build_doc_meta` inference fast path, `Block.forward` / `Inkling2Mini.hidden` `not torch.is_grad_enabled()` dispatch, and `_M` / `load()` lifecycle.
   - `train.py`: `save_submission_checkpoint(...)` idle-rank `prewarm_scorer_attn_kernels` + `prewarm_a12_infer_trunk` + Rank-0 `publish_prewarm_triton_cache` into `_orig_judge_triton_cache`.
3. **CRITICAL `TRITON_CACHE_DIR` rule in `model.py`**:
   - **Do NOT override `os.environ["TRITON_CACHE_DIR"]` to a per-PID `/tmp/..._p{os.getpid()}` directory at the top of `model.py`!** `judge.py` passes `<sd>/tmp/triton` as `TRITON_CACHE_DIR` to all 8 `nanotb.score` workers, which `train.py` pre-populates single-writer via `publish_prewarm_triton_cache`. Overriding `TMPDIR`/`TORCHINDUCTOR_CACHE_DIR`/`TORCH_EXTENSIONS_DIR` to `/tmp` in `model.py` is safe and included here; overriding `TRITON_CACHE_DIR` per-PID discards the prewarmed scorer cache and adds ~10–15 s of cold JIT inside `score_seconds`.
