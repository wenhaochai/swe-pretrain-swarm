# sr-71/ml130-g2-sconv-epilogue: G2 phase 0 (#50f2bd4)

This is v1_130m (gd_joint_opt) with the same math. In the CUDA fused-AttnRes path, `Block.forward` now calls two compiled graphs:
- `_attn_out_sconv_res` = `block_residual.float() + _attn_out_and_sconv(...)` (non-boundary layers);
- `_mlp_normed_sconv_res` = `(residual + _mlp_normed_and_sconv(...)).to(bf16)`.

Previously the residual add, the upcast and the cast ran eagerly as separate [N, D] passes after the opaque `sr54::static_sconv` + Inductor scale kernel. Now Inductor fuses scale, add and cast into one pass, and the backward casts move into the compiled bwd graph. The toggle is `model.G2_EPILOGUE`, default on.

Checks:
- `t_g2a_cpu.py`: on CPU (eager, `_fused_ar` forced on), hidden states and all 147 parameter grads are bit-identical with the toggle on vs off.
- On GPU, Inductor may contract mul+add into an FMA, which is ulp-level. The 200-step loss trace vs sr-71/ml130-profile checks this.

Run plan:
- Steps 1-200: G2 on (parity trace).
- Steps 200-680: in-run ABBA in 40-step blocks (pattern A B B A).
- Profiles at step 150 (G2) and step 260 (stock).
- If G2 warmup raises, the run falls back to the stock path and logs `[g2]`.

## Rev b (2026-12-04 14:30 UTC): self-contained parity
Job 7 (stock profile) sat in the queue for 4.7 h, so this tarball replaces it. `train.py` now first runs stock (g2=0) steps 1-200 as the reference. It then restores exactly the state the compile warmup restores: model and MTP weights, `opt.reset_from_model()`, a fresh MTP AdamW, an RNG reseed and a fresh loader at step 0. Then it runs g2=1 steps 1-200 and ABBA. Rank 0 prints `[ref_trace]`, `[loss_trace]` and a `[parity]` line checking the §3B gates. Tarball sha a1121dd6…
