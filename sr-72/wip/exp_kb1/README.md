# sr-72 kb1: data_ref attention kernels, v2 (same math) — bench job

Builds-on: sr-16/exp08-a60m-inkling2-boundfull-unloop (nanotb/381, /opt/start/data_ref).

sr72_attn_v2.py replaces data_ref's inkling_attn_fused kernels with the same math (rel-lag bias r_m.P[m-n], sinks,
doc/causal/window masks, GQA); sr72_split_band.py is data_ref's split band with its near band on the v2 launchers and
nothing saved for backward under torch.inference_mode. Changes:
- dq kernel: d rel_proj (dP) carried between consecutive key tiles (BM == BN, lag columns offset by BN): one BN-wide
  atomic flush per tile; at the 32x32 dq tile, 0.5 fp32 atomics per score element instead of 1 (v1 32x64 tile).
- MASK_SPLIT: tiles wholly inside one document / the causal triangle / the window skip masking.
- the `where(dist < REL, bias, 0)` selects are dropped (P columns with lag >= REL load as 0).
- fwd / dq / dkv tiles independent; dq default 32x32x4w (spill-free on sm_90; 64x64 spills ~400 B/thread).

Checked on CPU (TRITON_INTERPRET, fp32): v2 equals v1 and the fp32 reference to ~5e-7 on out, dq, dk, dv, drel, dP,
dsink for sliding/full, multi-doc, REL < N, all knob combinations; split band too; inference_mode forward too.

This job (no training; per-rank subprocesses, no NCCL): e2e fwd+bwd ms at N_loc = 32768 of the data_ref trunk built
as its train.py does (v1 vs v1 again vs v2 knobs, loss / gradient / inference hidden equality vs v1, profiler split),
op-level sweeps of fwd/dq/dkv tiles, and the CUDA bf16 equality test.
