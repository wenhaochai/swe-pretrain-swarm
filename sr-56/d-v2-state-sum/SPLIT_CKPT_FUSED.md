# Align split checkpoint `_pre`/`_post` with `Block.forward` fused AttnRes+RMSNorm routing

Pinned `inkling_ckpt.py` (`c53feded764df62c32f146e926de6fc6da51d1507074896bd94a8413f400234f`) was written before `model.py`'s `Block.forward` adopted the fused `inkling_attnres_v2` entrypoints:
- Sliding pre-attention calls `_BLOCK_AR(...)` + `rms_norm_f32(...).to(dtype)` instead of `_IAR2.block_attn_res_rms_norm(...)`.
- Full pre-attention (L3/L9) calls unfused `_BLOCK_AR(...)` (`fuse_ln=False`) + 3 separate `rms_norm_f32(...).to(dtype)` calls instead of `_IAR2.block_attn_res_rms_norm_3way(...)`.
- Post-attention boundary norm calls `unweighted_rms_norm_f32(...).to(dtype)` instead of `_IAR2.unweighted_rms_norm_bf16(...)`.
- MLP pre-norm calls unfused `_BLOCK_AR(...)` + `_MLP_POST` instead of `_IAR2.block_attn_res_rms_norm(...)` + `_MLP_POST_NORMED`.

`split_ckpt_fused.py` generates a temporary `inkling_ckpt` replacement whose `_pre` and `_post` mirror `Block.forward`'s exact `messages is None and M._fused_ar(hidden_states)` branches while keeping attention uncheckpointed (`12` attention forwards per step vs `24` under standard checkpointing). Not installed in `job/` or `/workspace/v2-state-sum56.tar.gz`.

`python -IB check_split_ckpt_fused.py /workspace/firstdiff56/control` ran a reduced D32, 12-layer CPU trunk with interpreted Triton kernels and BF16 RNE rounding:
- `split_stock` ran `nq_bwd=[[3, false], [1, false]]` and `rms_bwd=0`; `split_fused` restored `nq_bwd=[[3, true], [1, true]]`, `one_bwd=22`, `rms_bwd=5`, and kept `attn=12`.
- All **121,761** hidden-output and parameter-gradient elements matched bit-for-bit between `off` and `split_fused`, between `standard` and `split_fused`, and between `BATCH_STATE_SUM=False` and `True` under `split_fused`.

Caveat: on CUDA, `Block.forward` / `_MLP_POST_NORMED` force `torch.bfloat16` for `m_h`, whereas CPU `M.hidden` otherwise uses FP32 activations; native H100 preflight peak-HBM and step time are **unmeasured** (fused `_pre`/`_post` run inside `torch.utils.checkpoint`, so saved-tensor / recompute memory could shift the preflight threshold). Keep the batched state-sum treatment first; only consider this candidate if H100 preflight actually selects `ckpt=1 split_ckpt=1` and a native benchmark confirms lower step time without crossing the 68 GiB split-ckpt cap.
