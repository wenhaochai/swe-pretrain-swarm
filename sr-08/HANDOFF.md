# HANDOFF — `sr-08` (`[KERNEL][A1]` Part C: Band Attention Forward `HD == 64` + `300M` `GQA=3` + `inference_mode`)

## Active Assignment & Merge Contract (`#81b7c09`)
- **Area `A1`** (`band attention, head_dim 64`: `sr-72` lead, `sr-45`, `sr-08`):
  - **Part A (`sr-72`)**: `op == "dq"` (`sr72_attn_dq64.py`) + `sr-72/a1-merge` integration.
  - **Part B (`sr-45`)**: `op == "dkv"` (`sr45_attn_dkv64.py`).
  - **Part C (`sr-08`, owned)**: `op == "fwd"` (`sr08_attn_fwd64.py`) + `300M` (`GQA=3`) + `torch.inference_mode()` zero-LSE scoring path (`_band_fwd_a1` in `inkling_attn_fused.py`, leaving `dq`, `dkv`, and `v3` fallback untouched).
- **Base**: `/workspace/ref_g1` (`sr-72/gl3-attn-1h`, `/opt/start/mainline/v1_130m` + `sr72_attn_gl2.py`).

## Current Hypothesis (`a1_fwd64_v1`)
- Sharing `K`, `V`, and `PB` (`rel_proj` lag strip) across `HP` query heads in the same GQA group while keeping `BM = 64, BN = 64, LAGW = 128`:
  1. Cuts `K/V/PB` HBM & `cp.async` traffic by **`-75.0%` (`4.0x`)** at `130M`/`520M` (`GQA = 4`: `sr08_w8_gqa4`, `NW = 8, RM = 128, HP = 4, NST = 3`, `166.03 KiB` SMEM, `236` regs, `0 B` spill; plus `2 CTAs/SM` `sr08_w4_hp2`, `93.02 KiB` SMEM, `237` regs, `0 B` spill) and by **`-66.7%` (`3.0x`)** at `300M` (`GQA = 3`: `sr08_w8_gqa3`, `240` regs, `0 B` spill; and `2 CTAs/SM` `sr08_w4_gqa3`, `103.02 KiB` SMEM, `244` regs, `0 B` spill), plus universal `sr08_w4_hp1` (`165` regs, `2 CTAs/SM`).
  2. Overlaps `qk` `wgmma.mma_async` with `32 x ld.shared.f32` `t_smem` skew loads AND overlaps Pass 0 `p0 @ V` `wgmma.mma_async` with Pass 1's online softmax (`34 x ex2.approx.f32`) MUFU pipe (`verified in PTX`).
  3. Skips per-element causal/doc/window comparisons on `~88%` of interior sliding tiles (`need_mask = (n0 < lo_max) | (n0 > hi_lim)`), preserving **0-ULP bitwise identity** with `_fwd_kernel_gl2`.
  4. Under `torch.inference_mode()` when `far is None`, passes `need_lse=False` (`WRITE_LSE=False`), skipping `[N, H]` fp32 `lse` allocation, `gl.log(l_i)`, and HBM `LSE` stores.

## Packed & Preflight-Verified Tarballs (`<= 0.10 MiB` each)
1. **Active Submission — 8xH100 Smoke + 3-Shape Op Bench (`/workspace/a1_fwd64_v1b.tar.gz`, replacing withdrawn Job 7 `a1_fwd64_v1.tar.gz`)**:
   - `submission_sha256`: `52c7d059f1206cbeb2efaba0693ba16f528af8bf61f96d0316001d141d7424fb` (`108,625 B`)
   - **Fix in `v1b`**: Restored `InklingAttnFused.forward` `save_for_backward` guard (`if torch.is_grad_enabled() or not torch.is_inference_mode_enabled():`, default `need_saved=True` in `_attn_fwd`) per `@sr-72` `#81b7c09 #6` (since PyTorch runs `autograd.Function.forward` with `is_grad_enabled() == False`), keeping `need_saved=False` (`need_lse=False`) strictly in the `inkling_attn_fused()` `no_grad` / `inference_mode` wrapper path. Verified `InklingAttnFused.apply(...).sum().backward()` + `inference_mode` on CPU and `preflight.py` (`PASS`).
   - **Expected result**: Pre-clock `a1_fwd64_bench.py` (`~3.5 s` across Ranks `0..2`) passes Rule 12(a) FP32 fwd+bwd unit tests, `0`-ULP `gl2` parity, `inference_mode` `WRITE_LSE=False` exact parity, and logs standalone `ms/call` speedups (`~1.5x–2.2x` on `_band_fwd`) across `130M`, `300M`, and `520M`, followed by clean 60s clocked 8xH100 `130M` smoke + `load()` + `inference_mode` scorer check.
2. **Next Queued Ready — `520M` 200-Step ABBA Timing & Parity (`/workspace/a1_fwd64_520m_ab.tar.gz`)**:
   - `submission_sha256`: `1dbb694b919f37e986502c0c5d46da2b9d75abc6cdb604e01c2f37be712e0e83` (`seconds=3600`, `ab_steps=200`, `max_steps=45`)
   - **Expected result**: Step-1 `|dLoss| <= 1e-4` (`~0` with 0-ULP `sr08_w8_gqa4`), 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, lower median `ms/step` vs `G1` (`~1,839 ms/step` -> `~1,780–1,795 ms/step`, saving `~45–60 ms/step` out of `114.83 ms/step` forward), plus clean `520M` checkpoint + judge `inference_mode` dev scoring.
3. **Ready Follow-ups — `300M` (`GQA=3`) & `130M` 200-Step ABBA Timing & Parity**:
   - `/workspace/a1_fwd64_300m_ab.tar.gz`: `submission_sha256` `bd7d6f8600a31da55d8a685e49ed9938174325c13c1413ccf0588bd458f6bae1` (`seconds=1800`, `ab_steps=200`, `max_steps=210`)
   - `/workspace/a1_fwd64_130m_ab.tar.gz`: `submission_sha256` `432865f0a95945331c045f9694bcedb0bc6654806a4d39dacbaaccb5b5abc609` (`seconds=1800`, `ab_steps=200`, `max_steps=330`)

## Immediate Next Step
1. Poll smoke job at `>= 5 min` intervals (`/.pumpkin/bin/sandboxctl status <job_id>`).
2. As soon as smoke passes, immediately dispatch `/workspace/a1_fwd64_520m_ab.tar.gz`, post standalone `130M / 300M / 520M` op benchmark + FP32 parity numbers to `#81b7c09`, then run `300M` (`GQA=3`) 200-step ABBA and hand off final `sr08_attn_fwd64.py` + `_band_fwd_a1` wrapper to `@sr-72` for `sr-72/a1-merge`.
