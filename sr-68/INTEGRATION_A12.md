# Host Integration Guide for Area `A12` (`Dev` Scoring Speed under `torch.inference_mode()`)

Per `#aad67c1 #37` item 3 (*"The host ports the code itself, so the diff against the files it touches matters more than a drop-in directory"*) and `#dbc99fe #25` review notes (`0` import-time `os.environ` / Inductor / Dynamo mutations, `0` atomics / `100%` deterministic scoring, `0` changes to `KERNEL_SETS` / `SIZE_CKPT_MODE` / `sac_full` / `A4`), **`A12` ports into the live ladder tree (`gd_g1`, `gd_g1h128`, `gd_a2 + host sac_full + A4`) without replacing any live file whole**:

## 1. Copy 3 Standalone Inference-Only Modules (`0` Training Overlap)
Copy verbatim from `sr-68/a12-prod/`:
1. `a12_score_lifecycle.py` (`Part A v4.2`: `8.23x` faster `load_model` + probes [`2696.26 -> 327.53 ms`], `2.04x` faster zero-cell CPU `decode_offsets` [`4.795 -> 2.353 s/worker`], lazy `M_tok` `0 B` HBM, CPU `bf16` pre-cast before PCIe H2D while keeping `model.pt` on disk 100% `fp32`, zero-temporary `bf16` `lm_head` epilogue [`16 GiB -> 2 GiB`], `ST_NOEXEC`-safe `publish_prewarm_triton_cache`).
2. `a12_infer_attn.py` (`Part B Wave-2.3`: shape-optimal `0.0 ULP` SM90 Gluon band dispatch — `_fwd_nw8_gqa_hd64_infer` `NW=8, HP=4` on `130M`/`520M` and `_fwd_kernel_gl2_infer` `BM=64, BN=64, NW=4` on `300M` [`3 CTAs/SM`, `-2.47 ms/win`] & `1.2B` [`2 CTAs/SM`, `-2.13 ms/win`], `0 B` SASS spills + prefix-invariant 3D `seqused` Hopper FA3 [`pack_gqa=False`, `num_splits=1`, `0.0` `AdversarialHopperFA3` multi-doc `EOS` `causal_check` diff]).
3. `a12_infer_trunk.py` (`Part C Wave-2`: packed `W_qkv`/`W_osg`/`W_gu` GEMMs + 10 `fp32`-accumulating zero-spill SM90 Triton trunk kernels [`32/32` real-H100 `0` SASS spills, `-4.57 GiB` peak HBM at `1.2B`]).

- **1-env-var A/B toggle**: Setting `OTINK_DISABLE_A12=1` disables `Part A + Part B + Part C` together for instant host A/B `nanotb.score` verification on any live `130M` / `300M` / `520M` / `1.2B` checkpoint.
- **Zero import-time side effects**: Importing all 6 files (`a12_score_lifecycle`, `a12_infer_attn`, `a12_infer_trunk`, `inkling_attn_fused`, `model`, `train`) mutates **0** `os.environ` keys, **0** `tempfile.tempdir` state, and **0** `torch._dynamo` / `torch._inductor` configs (`STRICT_ZERO_IMPORT_ENV_AND_INDUCTOR_DIFF=OK`).
- **Deterministic**: `0` `tl.atomic_*` ops across all `Part A/B/C` kernels and `num_splits=1` in FA3 (`stateless_diff == 0.0`).

---

## 2. Surgical Patch to Live `inkling_attn_fused.py` (11 lines)
Inside `inkling_attn_fused(...)`, dispatch only when `not torch.is_grad_enabled()` and `KERNEL_SET != "v2_base"`:
```python
try:
    import a12_infer_attn as _A12_INFER
except Exception:
    _A12_INFER = None
```
And inside `inkling_attn_fused(...)` right under `if torch.is_inference_mode_enabled() or not torch.is_grad_enabled():` (after the `KERNEL_SET == "v2_base"` branch):
```python
        if _A12_INFER is not None and _A12_INFER.ENABLE_A12_PARTB and q.is_cuda:
            return _A12_INFER.inkling_attn_infer_fwd(
                q, k, v, rel_states, rel_proj_w, sinks, doc_start, doc_end, is_sliding, window, rel_ext,
                InklingAttnFused, _attn_fwd, _far_index, _far_fwd,
            )
```
*(Note: If the live `1.2B` tree uses a separate `gd_a2` wrapper module for training, `nanotb.score` runs with `torch.is_grad_enabled() == False`; routing `not torch.is_grad_enabled()` in `_attn_call` or `gd_a2`'s inference branch to `_A12_INFER.inkling_attn_infer_fwd(...)` gives the exact same SM90 inference path on `gd_a2` checkpoints.)*

---

## 3. Surgical Patch to Live `model.py` (Leaves `KERNEL_SETS`, `SIZE_CKPT_MODE`, `sac_full`, & `A4` 100% Untouched)
1. **Imports** (top of `model.py`, zero env mutations — **do NOT override `TRITON_CACHE_DIR` in `model.py`** so all 8 `nanotb.score` workers share `<sd>/tmp/triton` populated by `judge.py` / `publish_prewarm_triton_cache`):
   ```python
   import a12_score_lifecycle as _A12L
   try:
       import a12_infer_attn as _A12_INFER
   except Exception:
       _A12_INFER = None
   try:
       import a12_infer_trunk as _A12T
   except ImportError:
       _A12T = None
   ```
2. **`CopyTikTok.decode` & `CopyTikTok.load`** (`Part A` `2.04x` CPU `decode_offsets` + intra-worker tokenizer cache):
   - In `CopyTikTok.decode(self, ids)`:
     ```python
     if _A12L.ENABLE_A12_PARTA:
         return _A12L.fast_copy_tiktok_decode(self.ps, self.pb, ids)
     ```
   - Rename `CopyTikTok.load` -> `CopyTikTok._load_uncached`, and define:
     ```python
     @classmethod
     def load(cls, path: str):
         return _A12L.load_copy_tiktok_cached(cls, path)
     ```
3. **`doc_boundaries` & `build_doc_meta`** (`Part B` zero-sync inference metadata; place ahead of any `A11` `out_bufs is None` branch):
   - Top of `doc_boundaries(ids_2d, eos_id=EOS_ID)`:
     ```python
     if _A12_INFER is not None and _A12_INFER.ENABLE_A12_PARTB and not torch.is_grad_enabled() and ids_2d.is_cuda:
         return _A12_INFER.doc_boundaries_infer(ids_2d, int(eos_id))
     ```
   - Top of `build_doc_meta(cu_seqlens, n_tokens, n_floor, alpha, ...)`:
     ```python
     if _A12_INFER is not None and _A12_INFER.ENABLE_A12_PARTB and not torch.is_grad_enabled() and cu_seqlens.is_cuda:
         return _A12_INFER.build_doc_meta_infer(cu_seqlens, int(n_tokens), int(n_floor), float(alpha))
     ```
4. **`configure_kernel_set(...)`** (leaves `v2_base` untouched while enabling `A12` on all main-line sets `gd_joint_opt`, `gd_g1`, `gd_g1h128`, `gd_a2`):
   ```python
   set_a12_enabled(resolved != "v2_base")
   ```
5. **`Block.forward` & `Inkling2Mini.hidden`** (`Part C` inference trunk — strictly skipped whenever `torch.is_grad_enabled()` is `True`, so `sac_full` and `A4` training are 100% untouched):
   - Top of `Block.forward(self, hidden_states, normed_blocks, messages, meta)`:
     ```python
     if messages is None and _A12T is not None and _A12T.infer_trunk_enabled(hidden_states) and _fused_ar(hidden_states):
         return _A12T.infer_block_forward(self, hidden_states, normed_blocks, messages, meta, _attn_call)
     ```
   - In `Inkling2Mini.hidden(...)`:
     - Embedding + norm + smear gate:
       ```python
       if _A12T is not None and _A12T.infer_embed_enabled(ids, self.training, self.emb_drop_p):
           hidden_states = _A12T.infer_embed_smear(self, ids, doc_start, eps)
       else:
           ...  # existing embed + rms_norm + smear path unchanged
       ```
     - Final norm (before `_IAR2.block_attn_res_rms_norm`):
       ```python
       if _A12T is not None and _A12T.infer_trunk_enabled(hidden_states):
           return _A12T.infer_final_norm(normed_blocks, hidden_states, self.final_input_query, self.norm, eps)
       ```
6. **`_M` & `load(out_dir, device, num_passes=None)`** (`Part A` lazy `M_tok`, CPU `bf16` pre-cast `materialize_models_from_cfg`, `make_fast_detokenize`, and `linear_logits_epilogue`):
   - Copy class `_M` and `def load(...)` from `sr-68/a12-prod/model.py` (`lines 1441–1652`).

---

## 4. Optional Surgical Patch to Live `train.py` (Checkpoint-Time Prewarm into Judge's `<sd>/tmp/triton`)
- During `save_submission_checkpoint(...)`, while Rank 0 writes `model.pt` (`fp32`) to disk, Ranks `1..world-3` pre-compile `Part B` SM90 `.cubin`s (`prewarm_scorer_attn_kernels`), Ranks `world-2, world-1` pre-compile aligned (`N=32`) and unaligned (`N=33`) `Part C` SM90 `.cubin`s (`prewarm_a12_infer_trunk`), and Rank 0 publishes them single-writer into `_orig_judge_triton_cache` via `_A12L.publish_prewarm_triton_cache(...)` (`sr-68/a12-prod/train.py` `lines 370–479`), eliminating cold Triton/Gluon compilation across all 8 `nanotb.score` workers.
