# A3 Full-32K Attention (`sr-69` Part A `FAR_INPLACE` + `sr-46` Part B Fusions)

Exact-math full-32K + sliding-1024 attention kernel stack for all four ladder shapes (`130M`, `300M`, `520M`, `1.2B`):

- **Base**: Frozen `v1_130m` recipe + `G1` (`sr72_attn_gl`/`gl2` for `HD=64`) + `G1h128` (`sr53_attn_gl128` + `sr72_attn_gl2h` for `1.2B` `HD=128`) + `sr-69/a3-far-inplace` (`_far_desc`, unpacked FA3 `seqused`, `max_seqlen` tightening).
- **Part B (`sr46_a3_inplace_fusions.py`, `A3_PARTB_FUSED = True`, `0 B` spills on `sm_90a` across `HD=64` & `HD=128`)**:
  1. `far_desc_cu`: single-CTA fused `(cu_q, cu_k, used)` computation from `cu_seqlens`.
  2. `far_merge_inplace`: single-pass in-place `(out, lse)` Kahan log-sum-exp merge (`0` new `[N, H, HD]`/`[N, H]` temporary allocations) with per-CTA `doc_start` early-exit (`n_far == 0` skips all `out`/`o_f`/`lse_f` HBM traffic and never touches uninitialized/NaN FA3 `seqused` rows) plus fused `[H, N]` `lse_hn` write (eliminating `lse.t().contiguous()` in backward).
  3. `bwd_prep_do_delta_dsinks`: single-pass backward prep across **all** sliding + full layers (zero-copy `do` when `dout` is contiguous `q.dtype`, FP32 register `delta = sum(do * out)`, direct `s_dtype` `dsinks` output).
  4. `far_inplace_grad_add_3` + `A3_BWD_EMPTY = True`: single-launch 3-tensor `(dq, dk, dv)` in-place far-gradient accumulation with per-CTA `far_q`/`far_kv` early-exit, eliminating 3 `torch.zeros_like` HBM fills in `_far_bwd_inplace` while remaining immune to uninitialized/NaN inactive rows (`0.0 ULP` bit-exact vs `add_`).
- **Verification & 4-Shape Bench (`sr69_a3_bench.py`)**:
  - Runs `fp32_unit` (Rule 12a), 3-way full-32K timing & parity (`packed` vs `sr-69 inplace` vs `sr-69 inplace + sr-46 Part B`, cold + warm + `max_seqlen` + `inference_mode` + `bwd_empty_bitwise`), and sliding-1024 backward-prep speedup across all 4 ladder shapes (`130m`, `300m`, `520m`, `1_2b`) x 2 layouts (`single`, `multi`).
