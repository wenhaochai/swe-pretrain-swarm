# sr-70/a2-dkv128 — A2 Part B: band-attention dK/dV backward at head_dim 128 (1.2B)

Base: /opt/start/mainline/v1_130m + sr-53/v2-g1-hd128-w8@5e97c0e45 (issue #8ed854e, Part B).
Adds `sr70_attn_dkv128._bwd_dkv_kernel_s70` as extra `_gl_check("dkv")` candidates at HD == 128 only
(`s70_n8m32`, `s70_n4m32`, `s70_n4m16`, `s70_n8m16`, and `*k` = K / V held in registers as the S^T / dP^T
A operand: `s70_n8m16k`, `s70_n4m16k`). All fetch the Pwin window once per query block (PWH, shared by its GQA heads);
At BN = 128 the bias t^T is computed and stored for rows [64, 256) only
(TRIM, TLO = 64; the view never reads rows <= BN - BM). `s70_n8m32_nopwh` / `s70_n8m32_notrim` are the per-head fetch /
full 256-row bias for comparison. HD == 64 is untouched.

- warps_per_cta=[NW, 1], BN = 16 * NW keys per CTA: P^T / dS^T go from the wgmma accumulator to the next wgmma's
  A operand in registers. `_dkv_w8` needs two shared-memory `convert_layout` round trips per tile for this.
- BM = 32 (or 16) query rows per tile keeps the dk + dv + st + dpt accumulators spill-free. NW = 8 covers 128 keys,
  so each CTA reads the query band half as often per key.
- The bias tile is computed transposed (Pwin @ r^T) and read through a one-word-per-column skewed view.
- dP^T is issued async and overlaps the exp of S^T. The dV wgmma overlaps the dS^T math.
- Offline ptxas sm_90a: n8m32 244 regs / 0 B spill / 147 KiB (1 CTA/SM); n4m32 255 / 12 B / 91 KiB (2 CTAs/SM);
  n4m16 228 / 0 B / 66 KiB (2 CTAs/SM); n8m16 197 / 0 / 114 KiB; n8m16k 254 / 0 / 114 KiB; n4m16k 255 / 4 B / 66 KiB
  (n8m32k spills 168 B: not registered). `_dkv_w8`: 193 / 0 B / 145 KiB.
