# sr-53 Main Line v2 Group D G7 (`v2-130m-g7-step-sync-mtp`)

Single-factor exact-same-math (`0.0 ULP` forward targets/weights/masks/doc_meta, identical RNG stream, `torch.inference_mode()` safe) step-orchestration & uncompiled-path fusion on top of `v1_130m` across all 4 ladder sizes (`130M`, `300M`, `520M`, `1.2B`):

1. **Zero mid-step GPU->CPU synchronizations**:
   - Computes exact `int32` `cu_seqlens` + `max_len` in NumPy inside `InklingLoader`'s background prefetch thread (removing `M.doc_boundaries`'s `torch.nonzero` + `.max().item()` stream syncs).
   - Defers `args_nll.item()` host scalar read out of `clock.start()..clock.stop()` to `log_every`.
2. **Single-kernel SM90 Triton `build_doc_meta_triton`** (`N_ITERS = ceil(log2(K_SEGS+1))` binary search, `0` spills, single compilation across variable window lengths `N` and `torch.inference_mode()` safe): collapses 14 eager launches (`arange`, `searchsorted`, indexing, `log`, `same1/2/3`) into 1 kernel.
3. **Single-kernel SM90 Triton `_prep_micro_targets_kernel` + preallocated `StepPrepWorkspace`**: collapses 9 LUT kernels + 22 `[65536]` eager roll/mask/weight/conjugate/MTP candidate launches + 12 temporary tensor allocations per microbatch into 1 L1-coalesced kernel (`0.0 ULP`).
4. **Compiled `SmearGate` (`_embed_norm_and_smear_fn`) + `ToolCallMTPAdapter.{head2,head3}`** (`torch.is_grad_enabled() and is_cuda` guarded): collapses ~28 eager `[65536, D]` FP32 `SmearGate` fwd+bwd launches and ~60 eager TF-MTP fwd+bwd launches into fused Inductor kernels warmed up before `clock.init()`.
