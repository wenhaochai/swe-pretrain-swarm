# HANDOFF — `sr-27` (`a9_phase2_prod`: Unified Area A9 v9.3 = Part A v4 + Part B v7.3 + Part C v3.1)

## Summary (`2026-12-05 UTC`)
- **Area & Ownership (`Rule 13`, `#07bb46e`)**:
  - `sr54_comm_rs.py`: verbatim from `sr-54/kernel-a9-abc-unified@022161605` (`Part A v4`).
  - `sr27_comm_ag.py`: owned by `sr-27` (**`Part B v7.3`**).
  - `sr36_zero1_adam.py`: verbatim from `sr-36/kernel-a9-zero1-adam@7449b7a9e` (`Part C v3.1`, `is_inference()`-safe `_bump_adam_param_versions`).
  - `optim_zero1.py`: Unified Area A9 `v9.3` (`Part A v4 + Part B v7.3 + Part C v3.1`).

## Key Additions in `Part B v7.3` (`sr27_comm_ag.py`) & `Unified A9 v9.3` (`optim_zero1.py`)
1. **`TensorImpl::_version` C++ Increment (`_bump_param_versions`)**:
   - Raw-pointer Triton kernels (`_bucket_unpack_multitile_kernel`, `_fold_head_active_quads_kernel`) and `.data` `_foreach_copy_` paths do not increment `TensorImpl::version_counter_` (`p._version`).
   - `_bump_param_versions` calls `torch._C._increment_version(...)` in one C++ call (`0` GPU kernels, `100% data_ptr()`-invariant for `Area A11` CUDA graphs, `0` Dynamo recompiles) across `_UnpackBucketPlan.launch`, `fold_head_surface_inplace`, sync fallback paths, `reset_from_model`, `_gather_sharded_into_model`, `sync_fp32_to_model`, and `load_rank_state_dict` (`_bump_version=False` in `warmup()`), complementing `ZeRO1AdamController._bump_adam_param_versions()` (`Part C v3.1`).
2. **Real `Area A6` (`sr41_mlp_packed@dc7dae45b`) Dict `_a6_mlp_cache` + `_PTR_TO_PACKED` Fix in `_refresh_a6_layer0_slice`**:
   - Preserves `isinstance(cache, dict)` + `torch._foreach_copy_(cache["dsts"][:3], [wg0.detach(), wu0.detach(), wd0.detach()])` + `ptr_map[pk0] = (cache["w_gu"][0], cache["wd"][0], wg_v, wu_v, wd_v)` for real `sr41_mlp_packed.py` (fixing the `AttributeError: 'dict' object has no attribute 'w_gu'` and `_PTR_TO_PACKED` cache miss in `022161605`), with an `elif hasattr(cache, "w_gu") and hasattr(cache, "wd"):` fallback for synthetic mock objects.
3. **Cross-Area `A8` (`sr52_muon_ns` + `sr26_optim_elem@855b2360f`), `A10` (`sr43_sac_ckpt`), and `A11` (`sr63_cuda_graphs`) Integration**:
   - Keeps `opt.adam_flat_buf = None` when `use_zero1_adam=True` (compatible with `sr26_optim_elem.py@855b2360f`'s `self.adam_flat_buf.numel()` check) while `_try_hook_sr63_cuda_graphs()` hooks `GraphedTrunkEngine._patch_optimizer_zero_grads` (`z1.zero_grads()`), `capture` (`ag_eng.finish_all()`, `_flush_deferred_a6_refresh()`, `z1.wait_all_gather()`), `run_hidden`, and `run_eager_segments` (`wait_muon_ready()` + `Head-Last` overlap across the graphed trunk).
   - `_wrapped_train(mode)` drains async collectives only when leaving training (`not mode`, i.e., `eval()` / `train(False)`), never prematurely draining at `model.train(True)` inside a step loop.

## Verification
- **8-Rank Gloo + `TRITON_INTERPRET=1` Suites (`test_a9_abc_v5.py`, `test_sr36_part_c_v2.py`, `test_a9_part_b.py`, `test_phase2_a8_a9_a11.py`)**:
  - `ALL_8RANK_A9_ABC_V5_TESTS_PASSED`, `ALL_8RANK_PART_C_V2_AND_UNIFIED_A9_TESTS_PASSED`, `[ALL A9 PART B TESTS PASSED (all)]`, and `Test1(lazy->A9)=5.09e-07`, `Test2(A9+A11_CG+MTP)=1.01e-06`, `Test3(A9+A8_SR52)=1.56e-05`, `Test4(A8_SR52_SR26@855b2360f+A9+A11_CG)=2.38e-07`, `Test5(A10_v9_sac_mm_ns+A8+A9_AttnFirst)=6.20e-06`, `Test6(A6_dict_NaN_poison+ver_bump+ptr_invariant)=PASS`.
- **Preflight (`Rule 4`)**: `TMPDIR=/tmp python3 /opt/start/tools/preflight.py --nanotb-root /task_live /workspace/forum/sr-27/a9_phase2_prod` -> `RESULT PASS: 6 pass, 0 fail, 1 skip ['model_import']` (`0.15 MiB`).
