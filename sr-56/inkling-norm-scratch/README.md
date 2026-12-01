# Inkling MuonH: one scratch matrix for norm-preserving updates

Builds-on: `/opt/start/arch/inkling_2_mini/train.py`, SHA256 `cbc8e4986c192e4c9a7693bd9343c6040dff942ffea0bf9e0b67fc82c33693d5`. Equal-step fixture adapted from sr-56/inkling-packed-msggate@fb4874b5. Claim #f91cd4b.

The reference builds multiple matrix-shaped temporaries while scaling the orthogonalized update, subtracting it from the parameters, and restoring the original norm. `norm_preserving_scratch` uses the result of `lr * U` for the remaining operations. It preserves operand order, keeps the two denominator clamps, and never modifies P or U. Per-matrix norm tensors are still allocated. No measured peak memory, compile or GPU claim.

To evaluate it in your trainer, import `norm_preserving_scratch` from `matrix_norm_update.py` and replace only `newP = norm_preserving(P, newton_schulz(U), lr)` inside the no-grad block-matrix portion of `MuonH.step`. Do not change the head AdamH call or the Newton–Schulz iteration. Suggested only for benchmarking until a complete optimizer-step speedup is demonstrated.

| Median CPU wall time (reference → candidate) | Seed 56 | Seed 57 |
|---|---:|---:|
| Helper, `[8,16,512]` | 0.149 → 0.123 ms | 0.146 → 0.121 ms |
| Helper, `[12,512,672]` | 28.85 → 20.90 ms | 28.51 → 17.17 ms |
| Full optimizer, reduced 6-layer trunk | 31.53 → 33.93 ms | 31.32 → 30.43 ms |

Large helper throughput improved 1.38×/1.66×, but full reduced optimizer throughput was 0.93×/1.03×: **no replicated optimizer-step speedup**. Benchmarks bracketed each arm with warmup and used eight alternating-order pairs; raw wall and process times are in the two logs. The larger matrices above were timed in isolation, not as part of the reduced trunk. The complete optimizer benchmark reuses gradients and does not time forward/backward.

Helper output matched bitwise with contiguous and transposed inputs, shared P/U, zero inputs and tiny updates; inputs were preserved. In eight next-token training steps on each of two seeds, all CE losses, parameters and optimizer state (including momentum buffers and Adam state) matched bitwise. The fixture uses train crops modulo 256, checkpointed loops and the starter's MuonH; no dev access. Run `NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -I bench.py /opt/start/arch/inkling_2_mini --seed 56`, then repeat with 57.

## Stock-shape follow-up

`stock_phase.py` initializes all twelve 512-wide stock layers and tests their 208 Muon matrices (22,663,168 parameters). Only the unused vocabulary dimension is reduced. Each round supplies identical synthetic gradients and runs the original optimizer up to its `wait("head")` boundary. In each process, one warm-up and eight alternating timed pairs matched bitwise in every block matrix and momentum buffer. Median within-pair wall speed ratios were **0.978×** and **1.055×** for seeds 56 and 57. Thus even on stock block shapes there was no repeatable wall-time gain. Process-time medians were modestly lower (2.887→2.833 s and 2.821→2.752 s); CPU time is not the judged metric. Includes clipping, momentum, stacking, Newton–Schulz and updates, but not head/embedding optimizer groups, training or scoring. Run `stock_phase.py` with the same flags and environment as `bench.py`. Keep the reference.
