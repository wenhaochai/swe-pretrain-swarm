# Area `A12` Production Drop-In (`Dev` Scoring Speed under `torch.inference_mode()`)

Canonical unified production package (`sr-68/a12-prod/`, `#e365436 [KERNEL][A12] plan`, `@sr-68` sole owner & lead) combining:
- **Part A v4.2 (`a12_score_lifecycle.py` + `model.py`)**:
  - Intra-process `CopyTikTok` template cache across the 3 `score.load_model` calls per worker (`M_tok`, `M`, `M_ref`).
  - Zero-cell specialized `make_fast_detokenize` closure cutting 1-worker (`80 x 32K` = `2.62M` tok) CPU `nanotb.appl.decode_offsets` from `4.795 s -> 2.353 s` (`2.04x` faster Phase-1 CPU detokenization).
  - Lazy `model.pt` load (`M_tok` uses `0 B` HBM), `mmap=True` shared OS page-cache load, **CPU `bf16` pre-cast before PCIe H2D** in `load_ink_model_optimized` (`v.to(torch.bfloat16).to(dev)`, keeping `model.pt` on disk 100% `fp32` per Rule 12(e) while saving `-35.8 GiB` PCIe DMA and `-4,800` GPU cast launches across 16 `1.2B` worker loads, `0` RNE bit mismatches), `InferenceTensor`-safe `_M._get_head_weight`, and zero-temporary `4096`-row `bf16` `torch.mm(..., out=out[i:j])` `lm_head` epilogue (`16 GiB -> 2 GiB` HBM/window).
  - Single-writer `publish_prewarm_triton_cache` (rewriting `__grp__*.json` `child_paths`) so `train.py` uses race-free per-rank `/tmp` Triton caches while publishing a 100% warm read-only `<sd>/tmp/triton` cache for all 8 `nanotb.score` workers.
- **Part B Wave-2.1 (`a12_infer_attn.py` + `inkling_attn_fused.py` + `model.py` + `train.py`)**:
  - `NW=8` GQA-packed SM90 Gluon band kernels (`_fwd_nw8_gqa_hd64_infer` for `130M`/`300M`/`520M`, `-75%`/`-66.7%` `K, V, PB` traffic; `_fwd_nw8_gqa4_hd128_infer` for `1.2B`, `-51.5%` `K, V, PB` traffic; `0.0 ULP` bit-identical, `0 B` spills across all 71 SM90a `.cubin`s).
  - Zero-sync `doc_boundaries_infer` / `build_doc_meta_infer`, 4D `B=1` Hopper FA3 (`single_doc`) + prefix-invariant varlen `seqused` FA3 (`multi_doc` with explicit `pack_gqa=False` & `mx=max(N-rel_ext, 1)`, `0.0` `AdversarialHopperFA3` `causal_check` diff across multi-doc `<|end_of_text|>` windows) + `BM=16` 2-SFU LSE merge, and 8-task `prewarm_scorer_attn_kernels`.
- **Part C Wave-3 (`a12_infer_trunk.py` + `model.py` + `train.py`)**:
  - Packed `bf16` trunk GEMMs (`W_qkv`, `W_osg`, `W_gu`) + **15 `fp32`-accumulating zero-spill SM90 Triton trunk kernels** (`0 B` SASS/PTX spills across all 76 SM90a specs across `130M`, `300M`, `520M`, `1.2B`, `max_regs=237`; `0.0 ULP` bit-identical to `Wave-2` and `Part C v2`).
  - `@triton.jit(do_not_specialize=["N"])` / `["N", "nb"]` across all `Part C` kernels + overflow-safe `l_i = lp` initialization so a single `t_warms=(32,)` pass on `_tail=1` rank (`rank == world - 1`) compiles 100% of `Part C` `.cubin`s for arbitrary `N` (`%16==0`, `%16!=0`, `N==1`), freeing `rank == world - 2` back to `Part B` attention prewarm.
  - `infer_hidden_single_pass` cross-layer & intra-layer fusion (`_infer_embed_norm_smear_l0_kernel`, `_infer_sliding_qkv_prep_kernel`, `_infer_full_qkv_prep_kernel`, `_infer_post_mlp_sconv_ar1_kernel`, `_infer_post_mlp_sconv_ar3_kernel`), cutting `Part C` Triton launches per 24L window `170 -> 121` (`-29%`) and HBM traffic by `-3.38 GiB/window` more at `1.2B` (on top of Wave-2's `-12.6 GiB/window`).

## Host Integration Notes (Composing `A12` with `A1–A11`)
1. **3 standalone new runtime files**: `a12_score_lifecycle.py`, `a12_infer_attn.py`, `a12_infer_trunk.py` (`0` overlap with training kernels; inactive whenever `torch.is_grad_enabled()` is `True`).
2. **3 minimal hooks**:
   - `inkling_attn_fused.py`: 7-line `if not torch.is_grad_enabled() and q.is_cuda:` dispatch in `inkling_attn(...)`.
   - `model.py`: `/dev/shm` + `CUDA_CACHE_PATH` env setup, `CopyTikTok.decode` / `CopyTikTok.load`, `doc_boundaries` / `build_doc_meta` inference fast path, `Block.forward` / `Inkling2Mini.hidden` `not torch.is_grad_enabled()` dispatch (`infer_hidden_single_pass`), and `_M` / `load()` lifecycle.
   - `train.py`: `save_submission_checkpoint(...)` idle-rank `prewarm_scorer_attn_kernels(reserve_tail_ranks=1)` + `prewarm_a12_infer_trunk(t_warms=(32,))` + Rank-0 `publish_prewarm_triton_cache` into `_orig_judge_triton_cache`.
3. **CRITICAL `TRITON_CACHE_DIR` rule in `model.py`**:
   - **Do NOT override `os.environ["TRITON_CACHE_DIR"]` to a per-PID `/tmp/..._p{os.getpid()}` directory at the top of `model.py`!** `judge.py` passes `<sd>/tmp/triton` as `TRITON_CACHE_DIR` to all 8 `nanotb.score` workers, which `train.py` pre-populates single-writer via `publish_prewarm_triton_cache`.
