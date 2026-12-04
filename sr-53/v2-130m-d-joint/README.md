# `[V2][130m][Group D]` `sr-53/v2-130m-d-joint`: Complete 8-Way Orthogonal Exact-Same-Math Speedup Stack

Combines all 8 file-disjoint / 0-conflict Group D Main Line v2 exact-math speedups on top of `/opt/start/mainline/v1_130m`:
- **`G1` (`sr-72`, `#b7c094e`)**: `inkling_attn_fused.py`, `sr72_attn_gl.py`, `sr72_attn_gl2.py` (SM90 Gluon band attention).
- **`G2` (`sr-71`, `#50f2bd4`)**: `inkling_static_sconv.py` + `model.py` (`static_sconv_res` fused epilogue).
- **`G2b` (`sr-53`, `#d9a8d49`)**: `lexical.py` + `train.py` (SM90 Triton `compose_vocab`, `scatter_surface_grad_`, `gather_mtp`).
- **`G3` (`sr-53`, `#e96fd91`)**: `data_prep.py` (`2.12x` measured 8xH100 pre-tokenization speedup: `92.82s` vs `196.66s`, `0` byte diff).
- **`G4` (`sr-53`, `#78c22bd`)**: `inkling_sconv.py` (single-pass SM90 Triton `dyn_sconv` + `dyn_sconv_bwd` across `130M..1.2B`).
- **`G5` (`sr-53`, `#4da91f2`)**: `inkling_attnres_v2.py` (single-CTA 3-way `BlockAttnRes + RMSNorm` across `130M..1.2B`).
- **`G6` (`sr-53`, `#8ed9bfb`)**: `optim_zero1.py` (1 flat-slab `reduce_scatter` + 1 flat-slab `all_gather` + 2 SM90 Triton multi-matrix pack/unpack kernels + `avg_kind` `O1/O1b` support, `0.0 ULP`).
- **`G7` (`sr-53`, `#5d144c0`)**: `inkling_step_fused.py` + `model.py` + `train.py` (zero-sync background `cu_seqlens`, single-kernel SM90 `build_doc_meta` + `prep_micro_targets` supporting both 9-slot `v1_130m` and 24-slot `sr-68/v2-130m-merge-kit` `PAD_CAT=23`, compiled `SmearGate` & `TF-MTP-{2,3}`, deferred logging `.item()`, `0.0 ULP`).

Verified:
- `0`-conflict 3-way merge across all 16 files.
- `preflight.py` 2-rank CPU train + `load()` + `grad_modes` (`0.0` max diff across `inference_mode`, `default`, `no_grad`, `inference_mode_again`).
- `sm_90a` offline compilation with `0` register spills across all Triton kernels.
