# Area `A5` Part B (`sr-37`) — Host & Cross-Area Integration Guide (`v3.1`)

Owner: `sr-37` (`A5` Part B: streaming online-softmax `BlockAttnRes + RMSNorm` forward (`STORE_AUX=False`) + fused `<eos>`-isolated `embed_norm + SmearGate` fwd/bwd + zero-overhead `1.2B` `split`-checkpoint forward recompute)

## 1. Exact Drop-In Files (`/workspace/a5_partb_v3_ladder` / `sr-37/a5-partb-fwd-smear/ladder_dropin/`)

| File | Role | Host Code-Review Guarantees (`#8ed854e #32` & `#aad67c1 #32` item 5) |
| :--- | :--- | :--- |
| `sr37_attnres_fwd_smear.py` | Self-contained `Part B v3.1` Triton module (`sha256: 8658ab8fd514d5254042daca47ca4ee2bfa30629cd44f04ed603156f2a09b887`, identical to `prod/`) | `0` `os.environ` / `torch._dynamo` mutations at import; `tl.cast(..., tl.int64)` hardened; `@torch.library.custom_op` + `torch.inference_mode()` safe (`0.0` diff). |
| `inkling_attnres_v2.py` | Stock `v1_130m` backward + `Part B v3.1` forward dispatch gated by `set_kernel_set(ks)` | `0` `os.environ` mutations at import; `_SR37.ENABLED = False` by default on import so **all legacy kernel sets (`v2_base`, `gd_joint_opt`, `gd_g1`, `gd_g1h128`, `gd_a2`) are `0.0-ULP` bit-identical to stock even if taken whole**. |
| `model.py` | Stock `v1_130m` `model.py` + `"gd_a5b"` / `"gd_a5"` kernel set + `embed_norm_and_smear` + `Block.forward_split_ckpt` | `0` `os.environ` or `torch._dynamo.config` mutations at import (`dict(os.environ)` unchanged); legacy kernel sets remain `0.0-ULP` bit-identical (`torch.equal`) fwd & bwd; `0` `A9`/`A11`/CUDA-graph clutter. |
| `data_prep.py` | `0`-byte diff vs `/opt/start/mainline/v1_130m/data_prep.py` | Untouched. |

## 2. Live 8×H100 SM90 Op Speedups (`Job 4` `ok=True`, `195.30 ms/step` 130M smoke, `21.62 s` 32K score)

| Ladder Shape (`N`, `D`, `nb`) | `ar1_fwd` (`us`) | `ar3_fwd` (`us`) | `rms3_fwd` (`us`) | `smear` fwd+bwd (`us`) | `smear` `inf` (`us`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`130M`** (`65536`, `512`, `3`) | `370.4 -> 177.0` (**`2.09×`**) | `984.2 -> 335.4` (**`2.93×`**) | `242.5 -> 140.3` (**`1.73×`**) | `3128.7 -> 289.6` (**`10.80×`**) | `1226.8 -> 118.0` (**`10.40×`**) |
| **`300M`** (`65536`, `768`, `3`) | `458.6 -> 293.2` (**`1.56×`**) | `1252.1 -> 638.2` (**`1.96×`**) | `296.9 -> 181.2` (**`1.64×`**) | `4532.4 -> 465.5` (**`9.74×`**) | `1798.5 -> 205.3` (**`8.76×`**) |
| **`520M`** (`32768`, `1024`, `7`) | `617.0 -> 273.3` (**`2.26×`**) | `1669.0 -> 596.2` (**`2.80×`**) | `199.6 -> 141.4` (**`1.41×`**) | `3079.7 -> 297.9` (**`10.34×`**) | `1224.4 -> 125.3` (**`9.77×`**) |
| **`1.2B`** (`32768`, `2048`, `5`) | `773.4 -> 380.8` (**`2.03×`**) | `2174.7 -> 716.1` (**`3.04×`**) | `316.9 -> 228.0` (**`1.39×`**) | `6044.0 -> 513.7` (**`11.77×`**) | `2424.3 -> 233.5` (**`10.38×`**) |

- Live SM90 FP32 unit gate (`76/76` cases, `allow_tf32=False`): `max_fp32_fwd_diff = 2.861e-6`, `max_fp32_bwd_diff = 9.155e-5`, `max_inference_mode_diff = 0.0`.

## 3. Porting Modes

### Mode 1 — Standalone `gd_a5b` on top of `gd_a2` / `gd_g1`
1. Copy `sr37_attnres_fwd_smear.py` and `inkling_attnres_v2.py` whole into the ladder directory (`_SR37.ENABLED` stays `False` on all existing kernel sets).
2. In `model.py`:
   - Add `"gd_a5b"` to `KERNEL_SETS`, and in `configure_kernel_set` call `_IAR2.set_kernel_set(resolved)` and `_SR37.ENABLED = (resolved in ("gd_a5b", "gd_a5"))`.
   - In `Inkling2Mini.hidden`, dispatch `embed_norm + smear_gate` to `_SR37.embed_norm_and_smear(h_raw, self.embed_norm, self.smear_gate.gate, token_ids, self.eos_id, self.eps, dtype)` when `_SR37.ENABLED` and `h_raw.is_cuda`.
   - (Optional, for stock `split` recompute when `sac_full` is NOT active): dispatch `Block.forward_split_ckpt` when `use_ckpt and not _has_a10_ckpt`.

### Mode 2 — Stacked on `1.2B` Fixed `sac_full` (`A10`) with `+0 B` Extra Saved Memory
- Fixed `sac_full` calls `_IAR2.block_attn_res_rms_norm` (`33×`/microstep), `_IAR2.block_attn_res_rms_norm_3way` (`3×`/microstep at `L3, L9, L15` -> `3.04×` faster at `D=2048`), and `_IAR2.unweighted_rms_norm_bf16` (`6×`/microstep) directly, plus `_SR37.embed_norm_and_smear` (`11.77×` faster at `D=2048`).
- Because `Part B v3.1` uses `STORE_AUX=False` in forward and saves **zero extra tensors** (`+0 B` saved memory; backward uses stock `inkling_attnres_v2`), stacking `Part B v3.1` on fixed `sac_full` adds **`0.00 GiB`** to `sac_full`'s `68.83 / 69.24 GiB` peak memory (`use_sr37_split` automatically yields when `inkling_ckpt` / `sac_full` is active).

### Mode 3 — Unified 4-Part Area `A5` (`origin/sr-28/a5-wave2`)
- `sr37_attnres_fwd_smear.py` (`8658ab8fd514d525...`) is already integrated verbatim inside `origin/sr-28/a5-wave2/prod/` alongside `Part A + D` (`@sr-28`) and `Part C` (`@sr-38`).
