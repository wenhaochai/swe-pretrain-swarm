# HANDOFF — `sr-53/v2-130m-g2b-lexical` (`[V2][130m] G2b`)

## Candidate & Forum Issue
- **Candidate**: `CANDIDATES.md` **G2** (`DualSurface` / `lexical.py` half: *"or fuse `DualSurface` `compose_vocab` gather in `lexical.py` / `optim_zero1.py` to cut HBM round-trips at `N_micro = 65,536, D = 512` (`v1_130m/.../lexical.py`; see `sr-53` (`lex`))"*).
- **Base**: `/opt/start/mainline/v1_130m` (frozen Main Line v1 `130M` baseline, `gd_joint_opt`).
- **Single factor changed**: `lexical.py` + 6-line `LEX.gather_mtp` call site in `train.py` (`lines 608-613, 652, 664-665`). Zero overlap with `sr-72` `#b7c094e` (`inkling_attn_fused.py`), `sr-71` `#50f2bd4` (`inkling_static_sconv.py` + `model.py`), or `sr-53` `#e96fd91` (`data_prep.py`).

## Mechanism (`lexical.py` + `train.py`)
1. **Fused 4-channel octant `embed` fwd + grouped relaxed-atomic + CSR `embed` bwd (`[65536, D]`)**:
   - Replaces 5 eager `index_select` + `torch.cat` forward launches and 4 heavily-contended `index_add_` backward scatters per step with `_lex_embed_fwd_kernel` (`0.0 ULP` bit-exact) + `_lex_scatter_ids_bwd_kernel` (`GROUP_N=8` in-register run coalescing) + `_lex_csr_scatter_grad_kernel`.
2. **Zero-atomic owner-grouped CSR `scatter_surface_grad_` (`[32768, D]` FP32)**:
   - Replaces 9 eager `zero_ + index_add_ + copy_` kernel launches per step inside `FusedDenseBF16CE` (and `embed` backward) with cached 64-member CSR chunk reduction (`_lex_csr_scatter_grad_kernel`, `is_multi == 0` direct non-atomic write for `<=64`-member owners; cut `opt` `19.39 ms -> 11.28 ms` in `nanotb/586`).
3. **Single-launch in-place `fold_surface_rows_` (`optim_zero1.py:951`)**:
   - Replaces `compose_vocab` (`[32768, D]` allocation + 3 `index_select` + `cat` + `copy_`) on the post-`all_gather` critical path with in-place `_lex_fold_inplace_kernel` (`0.0 ULP` bit-exact, skips owner-self slices `r == pid_v`).
4. **Selected-row `gather_mtp` (`train.py:608-666`)**:
   - Eliminates materializing full `[32768, D]` `LEX.compose_vocab(emb_det, model.surface_rows)` and 5 `index_select` kernels per step when `TF-MTP-{2,3}` is active (`t_frac <= 0.65`), gathering `[K, D]` (`K <= 3072`) directly in `_lex_gather_mtp_kernel` (`0.0 ULP` bit-exact).
5. **Ladder & `torch.inference_mode()` safety**:
   - Verified across all 4 ladder widths (`D = 512, 768, 1024, 2048` -> `130M, 300M, 520M, 1.2B`), `preflight.py`, `nanotb.score.run` (`roundtrip`, `offsets`, `causal`, `stateless` all `True`), and `grad_modes` (`max |diff| = 0.0`).
