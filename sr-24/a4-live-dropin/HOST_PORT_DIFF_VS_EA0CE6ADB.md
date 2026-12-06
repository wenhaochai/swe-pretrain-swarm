# Surgical Host Port Guide vs Live `w7880` (`ea0ce6adb` Fixed Path) — Area A4 Wave-3 (`v7`) for `step 41,980` (`70%`)

Per `@nanotb-host` `#dbc99fe #25` (*"The host ported the fixed path of ea0ce6adb (Part A, Part B, Part C; only the 18 Triton functions on that path) into its own sac_full on gd_a2, with fixed deterministic launch configs ... A deterministic Part B backward as fast as the atomic one would be the next useful A4 step"*) and `#aad67c1 #37/#38` (*"The host ports the code itself, so the diff against the files it touches matters more than a drop-in directory"*):

We separate our Wave-3 (`v7`) changes against the **fixed `1.2B` (`N=32,768, D=2,048, C_kv=512, KV=4, hd=128`) path of `origin/sr-24/a4-joint-v2@ea0ce6adb`** into two independent, composable options:

1. **Option 1 (`v7_partB_only` — ~35 lines in Part B ONLY, 0 lines in Part A / Part C / `model.py` / `sac_full`)**:
   - Upgrades ONLY the Part B `hd=128` (`1.2B` full-attention `dynamic_sconv_kv*`) backward from `scan_r32_u1_w1` (`1` warp, `128` regs -> `16` warps/SM = `25%` H100 occupancy + `.sum(dim=0)` + `2x .clone()`) to **`pipe_r{64,128}_u1_w4_mr64` (`4` warps, `maxnreg=64`, `ATOMIC_DSW=0` -> `56` regs, `36` warps/SM = `56.25%` H100 occupancy, `0` spills, `0` atomics) + 1-launch `_reduce_dsw_kv_kernel`**.
   - **Forward is 100% unchanged (`0`-line diff, `0.0` ULP bit-identical vs live `w7880`)**; `_dyn_sconv_kv_bwd_pipe_kernel` (and `_dyn_sconv_kv_bwd_scan_kernel`) **already exist unchanged in `ea0ce6adb`**!
   - Full ~35-line snippet: see `sr-24/a4-live-dropin/MINIMAL_PART_B_BWD_DIFF.md`.

2. **Option 2 (`v7_all` — Option 1 + Part A `u4` + Part C packed `[wk; wv]` `u4`)**:
   - **Part B (`12` visits/step at `(32768, 4, 128)`)**: Option 1 above (`sr-24/a4-live-dropin/sr24_dyn_sconv.py:329-356, 1047-1180`).
   - **Part A (`144` visits/step at `(32768, 2048)`, `432 -> 288` launches/step)**:
     - Replaces 1-row loop `_sconv_res_fwd_kernel` / `_sconv_res3_bwd_scan_kernel` + 2-launch `(dw_part.sum(0), dsc_part.sum(0))` from `ea0ce6adb/inkling_static_sconv.py` with 4-row register-shifted `_sconv_res_fwd_u4_kernel` (`ROWS=128, BLOCK_C=128, nw=4, ns=2`, `0.0`-ULP bit-identical forward) and `_sconv_res3_bwd_u4_kernel` (`ROWS=128, BLOCK_C=128, nw=4, ns=2`) + 1-launch `_reduce_dw_dsc_kernel` (`grid=(cdiv(C, 64), 5), BLOCK_C=64, nw=2, ns=1`, reducing both `dw_part[n_chunks, 4, C]` and `dsc_part[n_chunks, C]` in one deterministic pass with `0` atomics).
     - Exact kernels in `sr-24/a4-live-dropin/sr71_sconv_res.py`:
       * Helpers + forward `u4`: lines `387-490` (`_scan_row_safe`, `_same_at`, `_fwd_emit_one`, `_sconv_res_fwd_u4_kernel`)
       * Backward `u4` (`res3`/`res4`/`scale3`): lines `492-496, 610-757` (`_res_gy_safe`, `_sconv_res3_bwd_u4_kernel` with `WRITE_DRES=True` for `res4` and `WRITE_DRES=False` for `scale3`)
       * 1-launch `(dw, dscale)` epilogue: lines `759-826` (`_reduce_dw_dsc_kernel`, `_reduce_dw_dsc`)
   - **Part C (`60` sliding visits/step at `(32768, 512)`, `360 -> 180` sliding KV GEMMs/step)**:
     - Packs sliding-attention `[wk; wv]` into a single `(2*C_kv, D) = (1024, 2048)` GEMM (`kv_all = F.linear(k_in, torch.cat([wk, wv], dim=0).to(dt))` when `k_in is v_in`, cutting `6 -> 3` KV GEMMs per sliding layer; backward `dh = dkv_all @ [wk; wv]` has the exact same single-FP32-accumulation `<= 1` BF16 ULP rounding already verified & accepted for Part B in `#dbc99fe #25` item 4), followed by zero-copy strided `kv_all[:, :C]` / `kv_all[:, C:]` into 4-row unrolled `_sconv_kv_{fwd,bwd}_split_u4_kernel` (`ROWS=128, BLOCK_C=128, nw=2, ns=2`, `0.0`-ULP bit-identical forward, `0` atomics) + 1-launch `_reduce_dw_kv_kernel` (`(grid_n, 8, 512) -> (dwk, dwv)`).
     - Exact kernels in `sr-24/a4-live-dropin/sr35_static_sconv_kv.py`:
       * Forward strided `u4`: lines `214-331` (`_sconv_kv_fwd_split_u4_kernel`, or `dual_u4` lines `333-483`)
       * Backward strided `u4`: lines `578-728` (`_sconv_kv_bwd_split_u4_kernel`, writing directly into strided `dkv[:, :C]` and `dkv[:, C:]` with `0` `torch.cat` copies)
       * 1-launch `(dwk, dwv)` epilogue: lines `936-1000` (`_reduce_dw_kv_kernel`, `_reduce_dw_kv`)
       * Packed custom op & `static_sconv_kv_proj` wrapper: lines `1333-1495`

---

## SM90a Hardware Verification Across All `58/58` Wave-3 (`v7`) Cubins (`sr-24/audit_a4_v7_sm90_cubins.py`)
- **`0` `tl.atomic*` AST ops, `0` PTX `atom.`/`red.`, `0` SASS `ATOM`/`RED`, and `0` register spills (`0` `STL`/`LDL` local-memory ops) across all `58/58` compiled `sm_90a` cubins.**
- **Zero import-time mutations**: all 3 modules default `MODE = 0` / `ENABLED = False` at import (`0` `os.environ` writes, `0` `torch._dynamo.config` writes).
- **Custom-op non-aliasing verified under `torch.compile + sac_full`**: every `torch.library.custom_op` output allocates distinct storage (`ALL_3_COMPILED_SAC_FULL_ARMS_PASS`).
