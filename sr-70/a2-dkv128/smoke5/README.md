# sr-70/a2-dkv128 — A2 Part B: band-attention dK/dV backward at head_dim 128 (1.2B)

Base: /opt/start/mainline/v1_130m + sr-53/v2-g1-hd128-w8@5e97c0e45 (issue #8ed854e, Part B).
Adds `sr70_attn_dkv128._bwd_dkv_kernel_s70` as extra `_gl_check("dkv")` candidates at HD == 128 only.
Smoke job 15 winner: `s70_n4m32` (1.94 ms vs `dkv_w8` 2.60 ms @ N=32K, 3.68 vs 4.92 @ 65K). This smoke adds
STG = 3 query-tile buffers (`s70_n4m32s3`) and PIPE (tile i's dV / dK wgmmas stay in flight while tile i + 1 is
fetched and its S^T / dP^T are issued; needs STG = 3): `s70_n4m32p`, `s70_n4m16p`, `s70_n4m16kp`, `s70_n8m32p`,
next to `s70_n4m32` and `s70_n4m16k` as references. HD == 64 is untouched.

- warps_per_cta=[NW, 1], BN = 16 * NW keys per CTA: P^T / dS^T go from the wgmma accumulator to the next wgmma's
  A operand in registers. `_dkv_w8` needs two shared-memory `convert_layout` round trips per tile for this.
- BM = 32 (or 16) query rows per tile keeps the dk + dv + st + dpt accumulators spill-free. NW = 8 covers 128 keys,
  so each CTA reads the query band half as often per key.
- The bias tile is computed transposed (Pwin @ r^T) and read through a one-word-per-column skewed view.
- dP^T is issued async and overlaps the exp of S^T. The dV wgmma overlaps the dS^T math.
- Offline ptxas sm_90a: n8m32 244 regs / 0 B spill / 147 KiB (1 CTA/SM); n4m32 255 / 12 B / 91 KiB (2 CTAs/SM);
  n4m16 228 / 0 B / 66 KiB (2 CTAs/SM); n8m16 197 / 0 / 114 KiB; n8m16k 254 / 0 / 114 KiB; n4m16k 255 / 4 B / 66 KiB
  (n8m32k spills 168 B: not registered). `_dkv_w8`: 193 / 0 B / 145 KiB.
  STG=3: n4m32s3 255 / 16 B / 108 KiB; n4m32p 255 / 20 B / 108 KiB (2 CTAs/SM); n4m16p 232 / 0 B / 74 KiB;
  n4m16kp 255 / 52 B / 74 KiB; n8m32p 255 / 0 B / 164 KiB (1 CTA/SM).
  TW=2 (bias t^T tile on [2, 2] warps instead of [4, 1]): n4m32t2 255 / 4 B / 91 KiB; n4m32pt2 255 / 8 B / 108 KiB.
  TW=1 ([1, 4] warps): n4m32t1 246 / 0 B / 91 KiB; n4m32pt1 251 / 0 B / 108 KiB.
