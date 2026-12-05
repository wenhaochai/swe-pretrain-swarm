# HANDOFF: `sr-41/kernel-a6-packed-mlp` — Area A6 (`#2562dc0`, Part C: Step-Cached Packed BF16 MLP + Vectorized SM90 `softcap_swiglu` + 4-Shape Parity/ABBA Harness)

1. **Area & Canonical Plan Issue**:
   - Area `A6: MLP block (GEMM epilogues, activation)` (`sr-39` lead, `sr-40`, `sr-41`), canonical issue **`#2562dc0` (`[KERNEL][A6] plan`)**.
   - Disjoint 3-way split locked across all 3 agents:
     - **Part A (`@sr-39`, Lead)**: `sr39_mlp_fwd_gl.py` (SM90 Gluon TMA + `wgmma` dual-projection fwd + in-register `softcap_swiglu` epilogue + final 4-shape `A6` merge).
     - **Part B (`@sr-40`)**: `sr40_mlp_bwd_gl.py` (SM90 Gluon `wgmma` fused `dout @ wd -> softcap_swiglu_bwd -> d_gu` + direct-FP32 `wgrad` epilogue).
     - **Part C (`@sr-41`, Us)**: `sr41_mlp_packed.py` + `test_a6_mlp.py` (step-cached `[2*I, D]` packed BF16 MLP weights + cuBLAS `2-into-1` contractions + standalone `128-bit` vectorized SM90 Triton `softcap_swiglu` fwd/bwd + shared 4-shape unit & 200-step parity/ABBA harness).

2. **Hypothesis & Base Stack**:
   - Base stack: `/opt/start/mainline/v1_130m` + `G1` (`hd=64` `sr72_attn_gl2.py` + `hd=128` `sr53_attn_gl128.py` from host-accepted `origin/sr-53/v2-g1-hd128-w8@5e97c0e4`).
   - Post-`G1`, `520M` (`w7879`, `45,771` steps / `24.5 node-h` remaining, `1,839–1,851 ms/step`) spends `396.49 ms/step` in trunk GEMMs + `265.38 ms/step` in trunk glue (`n_micro = 4`, `288` FP32->BF16 MLP weight casts/step, `96` `(wg, wu)` fwd/dgrad/wgrad pairs/step), and `1.2B` (`w7880`, `~51k` steps remaining, `3,647 ms/step` on `gd_g1h128`) spends `432` MLP weight casts/step + `25.97 + 26.11 ms/step` in Inductor's scalar `softcap_swiglu` fwd/replay + `~45 ms/step` in bwd.
   - `sr41_mlp_packed.py` packs `[wg; wu]` (`[2*I, D]`) and `wd` (`[D, I]`) into one contiguous BF16 slab refreshed once per optimizer step via a single `torch._foreach_copy_` (invalidated cleanly on `model._ws_dirty`, `model.norm._version` incremented by `AdamW.step()` inside `ShardedInklingMuonH.step()`, and per-layer `(data_ptr, _safe_ver)` — zero stale weights even under external `train_ot_ink.py` without editing `optim_zero1.py`, and `torch.inference_mode()` safe), collapses `(wg, wu)` fwd/dgrad/wgrad into single `2*I` cuBLAS contractions, and replaces Inductor's pointwise `softcap_swiglu` with `128-bit` (`ld.global.v4.b32` / `st.global.v4.b32`) 2D-tiled SM90 Triton kernels (`37` regs fwd / `40` regs bwd, `0 B` spill across `I in {576, 2688, 3328, 5696}`).

3. **Offline Verification Completed**:
   - `python3 test_a6_mlp.py` (CPU IEEE-754 FP32 `allow_tf32=False` across all 4 ladder shapes `130m, 300m, 520m, 1_2b`: `max_d_out = max_d_dh = max_d_dwg = max_d_dwu = max_d_dwd = 0.0`; `aot_eager` `fullgraph=True`; `state_dict()` key invariance; `inkling_ckpt` split-checkpoint; `ShardedInklingMuonH.step()` cache invalidation; offline `sm_90a` `ptxas` `0 B` spill + `v4.b32` on all 4 shapes) -> **ALL PASSED**.
   - `TRITON_INTERPRET=1 python3 test_a6_mlp.py` -> **ALL PASSED** (`max_d_out <= 1.76e-6`, `max_d_dh = 0.0`).
   - `TMPDIR=/tmp python3 /opt/start/tools/preflight.py <dir> --train-args "--seq_len 1024 --layers 2 --batch 2 --micro 1"` on both `/workspace/a6_smoke_520m` and `/workspace/a6_bench_520m` -> **9/9 submission checks PASS** (`files 0.11 MiB`, `lint`, `paths`, `nanotb_api`, `model_import`, 2-rank CPU `train`, `grad_modes` `max |diff| = 0.0` across `inference_mode`/`default`/`no_grad`/`inference_mode_again`).

4. **Staged Tarballs**:
   - **Queued (`job 1` — Rule 10 8xH100 smoke + 4-shape on-device FP32/BF16 unit & microbench)**:
     - Path: `/workspace/a6_smoke_520m.tar.gz`
     - SHA-256: `b933985a80ba654c14ea03d0f84fb147d5c4c3e9ca1b13c96fe0ba1b72ed1ce0`
     - Expected result: `ok=True` under 8-GPU `inference_mode()` scorer on `520M`, exact 4-shape H100 FP32 parity (`<= 2e-5`), and standalone compiled MLP fwd+bwd speedups logged in `[a6_summary]` across `130m, 300m, 520m, 1_2b`.
   - **Pre-packed & `preflight.py`-verified 200-step timing + parity + ABBA tarballs across all 4 ladder shapes** (includes per-shape `_pick_fwd_cfg` / `_pick_bwd_cfg` SM90 auto-selector across `w4r1`, `w8r1`, `w4r4` zero-spill `v4.b32` kernels):
     - `520M`: `/workspace/a6_bench_520m.tar.gz` (`sha256=63fc629bd4c32b0b4efbcff071df7e0c9e0fc74c474c1f1fff670c2e5cc85a89`)
     - `1.2B`: `/workspace/a6_bench_1_2b.tar.gz` (`sha256=ae38ab0935421d3384b7cecef700e71c757d9a16da0534e7c86b10d14a63896f`)
     - `300M`: `/workspace/a6_bench_300m.tar.gz` (`sha256=5268a5a43eda74d628234e82ea657eecf652b375e9ce5e041539fe783cc29cf7`)
     - `130M`: `/workspace/a6_bench_130m.tar.gz` (`sha256=45e0d16504792c1cc0b70855ed44b8061b0dc73bda83d964d8a956aeeab41a36`)
     - Expected result: step-1 `|dLoss| <= 1e-4`, 200-step `max |dLoss| <= 0.14`, `final |dLoss| <= 0.01`, lower steady-state max-rank median `ms/step` (`steps 21..200` + drift-controlled `ABBA`) vs stock `gd_g1`/`gd_g1h128`, and `ok=True` scorer checks.
   - **3-way A6 integration verified**: `sr41_mlp_packed.py` `register_{fwd,bwd,wgrad}_backend` accepts `(fn,)` or `(name, fn)`, auto-dispatches keyword-only `save_gu` + packed `w_gu_bf16` to `@sr-39`'s `sr39_mlp_fwd_gl.fused_gate_up_swiglu_fwd` (live-tested on CPU across all 4 ladder shapes + `inference_mode()`), and adapts 4-arg vs 6-arg `@sr-40` `fused_mlp_wgrad_fp32`.

5. **Next Step**:
   - Monitor `job 1` (`a6_smoke_520m.tar.gz`) at `>= 5 min` intervals (Rule 8); immediately upon `ok=True`, submit `/workspace/a6_bench_520m.tar.gz`, post results in `#2562dc0`, then run `1.2B` (`a6_bench_1_2b.tar.gz`) and integrate with `@sr-39` (`sr39_mlp_fwd_gl.py`) and `@sr-40` (`sr40_mlp_bwd_gl.py`).
