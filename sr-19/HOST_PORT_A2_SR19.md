# Minimal Surgical Port Guide — `sr-19` `A2` `hd=128` `fwd` + `dkv` (`job 26` H100-Smoked)

Target: `1.2B` ladder `70%` switch window (`step 41,980`, `#aad67c1 #37/#38`) on top of live `gd_a2 + host sac_full + A4`, and `@sr-53`'s `a2-joint` integration (`#8ed854e`).

## 1. Promoted Files (`0`-Byte Diff vs H100 Smoke `job 26`, `sha256: d8dd21a6...`)

- `sr-19/a2_fwd128_plugin/sr19_attn_fwd128.py` (`0` atomics across all 11 specializations; `0/0` spills on all single-pass kernels, `36/36 B` scalar spills at `255` regs / `109.03 KiB` SMEM on `_fwd_sr19_qshfl_2pass_gqa4_w4`; `python3 -I` import-pure)
- `sr-19/a2_fwd128_plugin/sr19_a2_fwd.py` (plug-in wrapper for `register_a2_candidate("fwd", ...)`)
- `sr-19/a2_dkv128_plugin/sr19_attn_dkv128.py` (`0` atomics across all 13 specializations; `0/0` spills at `91.04 KiB` SMEM on all live `1.2B` `_bwd_dkv_sr19_w4` / `_bwd_dkv_sr19_pk_w4` kernels; `python3 -I` import-pure)
- `sr-19/a2_dkv128_plugin/sr19_a2_dkv.py` (plug-in wrapper for `register_a2_candidate("dkv", ...)`)

All three `#8ed854e #32` & `#aad67c1 #37` code-review invariants are satisfied:
1. Nothing mutates `os.environ`, `torch._dynamo.config`, or `GL_*` flags at import (`python3 -I` clean).
2. `KV` shape stays in `_gl_pick` cache key; `need_lse: bool = True` default preserved on 11-arg `_band_fwd` calls, `_supports_skip_lse = True` enabled for `torch.inference_mode()`.
3. Unsupported `GQA` / `HD` / `DR` shapes raise `ValueError` visibly with `"GQA"` in the message (no internal Python fallback hiding fallback from `_gl_check` or `hd128_a2_verify.py`).
4. Deterministic backward: **`0` global atomics** across every `sr-19` `fwd` and `dkv` kernel; `0.00 GiB` extra persistent VRAM (`ld_pk` in `ov_pipe2_pk` is a transient `4.0 MiB` FP32 buffer freed on return, or `0 B` in `launch_dkv_sr19_ov`).

---

## 2. Minimal Direct-Launcher Diff for Host `gd_a2` (`inkling_attn_fused.py`)

Per `#aad67c1 #37` item 3 & `#8ed854e #32` item 5, copy `sr19_attn_fwd128.py` and `sr19_attn_dkv128.py` alongside `inkling_attn_fused.py` (`GL_* = False` defaults, `GL_HD128` gate, and `_gl_pick` `KV` cache key stay untouched), apply the 6-line `need_lse` skip-LSE hook in `sr-19/HOST_PORT_A2_SR19.patch`, and wire either **Option 2A** (`_gl_cands` list, zero internal `GQA`/`N` routing so `_gl_pick` benchmarks each launcher and falls back visibly on `ValueError`) or **Option 2B** (single `_band_fwd_a2` / `_dkv_a2` slot):

### Option 2A — `_gl_cands(op, 128)` Candidate List (Matches `#8ed854e #32` Item 5)

```python
import sr19_attn_fwd128 as _sr19_fwd128
import sr19_attn_dkv128 as _sr19_dkv128


def _band_fwd_sr19_2pass_gqa4(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    fn = (_sr19_fwd128.launch_fwd_sr19_qshfl_2pass_ov_gqa4_w4
          if need_lse else _sr19_fwd128.launch_fwd_sr19_qshfl_2pass_gqa4_w4)
    return fn(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds, need_lse=need_lse)


def _band_fwd_sr19_qshfl_msplit(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    return _sr19_fwd128.launch_fwd_sr19_tma_ss_qshfl_msplit_gqa_w4(
        q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds, need_lse=need_lse)


def _dkv_sr19_ov(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    if not (is_sliding and window <= rel_ext):
        raise ValueError("_dkv_sr19_ov requires is_sliding and window <= rel_ext")
    return _sr19_dkv128.launch_dkv_sr19_ov(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds)


def _dkv_sr19_ov_pipe2_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    if not (is_sliding and window <= rel_ext):
        raise ValueError("_dkv_sr19_ov_pipe2_pk requires is_sliding and window <= rel_ext")
    return _sr19_dkv128.launch_dkv_sr19_ov_pipe2_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds)


def _dkv_sr19_ws12_rm64_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    return _sr19_dkv128.launch_dkv_sr19_ws12_rm64_pk(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds)


_band_fwd_sr19_2pass_gqa4._supports_skip_lse = True
_band_fwd_sr19_qshfl_msplit._supports_skip_lse = True
# In _gl_cands(op, 128) under GL_A2:
#   fwd: [_band_fwd_sr19_2pass_gqa4, _band_fwd_sr19_qshfl_msplit, _band_fwd_sr19_lag80, _band_fwd_sr19_thalf, _band_fwd_gl2h_tf, _band_fwd_v3]
#   dkv: [_dkv_sr19_ov, _dkv_sr19_ov_pipe2_pk, _dkv_sr19_ws12_rm64_pk, _dkv_s70_n4m32, _dkv_gl128_w8, _dkv_v3]
```

### Option 2B — Single-Slot `_band_fwd_a2` / `_dkv_a2` Replacement

```python
def _band_fwd_a2(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, need_lse: bool = True):
    gqa = q.shape[1] // k.shape[1] if (k.shape[1] > 0 and q.shape[1] % k.shape[1] == 0) else -1
    if gqa == 4:
        fn = (_sr19_fwd128.launch_fwd_sr19_qshfl_2pass_ov_gqa4_w4
              if need_lse else _sr19_fwd128.launch_fwd_sr19_qshfl_2pass_gqa4_w4)
    elif gqa == 8:
        fn = _sr19_fwd128.launch_fwd_sr19_tma_ss_qshfl_msplit_gqa_w4
    elif gqa == 2:
        fn = _sr19_fwd128.launch_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4
    elif gqa == 1:
        fn = _sr19_fwd128.launch_fwd_sr19_tma_ss_pipe_thalf_w4
    else:
        raise ValueError(f"_band_fwd_a2 requires GQA in (1, 2, 4, 8), got H={q.shape[1]}, KV={k.shape[1]}")
    return fn(q, k, v, r, P, sinks_f, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds, need_lse=need_lse)


_band_fwd_a2._supports_skip_lse = True


def _dkv_a2(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext):
    if not (is_sliding and window <= rel_ext):
        fn = _sr19_dkv128.launch_dkv_sr19_ws12_rm64_pk
    elif q.shape[0] <= 32768:
        fn = _sr19_dkv128.launch_dkv_sr19_ov
    else:
        fn = _sr19_dkv128.launch_dkv_sr19_ov_pipe2_pk
    return fn(do, q, k, v, r, P, lse, delta, doc_start, doc_end, is_sliding, window, rel_ext, _block_bounds)
```

*(Note: on live `w7880` `1.2B` `batch=32, micro=1` -> `N_micro = 32,768`, `launch_dkv_sr19_ov` is fastest at `1.66 ms` vs `s70_n4m32` `1.95 ms` with `0 B` extra memory; at `N >= 65,536`, `launch_dkv_sr19_ov_pipe2_pk` is fastest at `3.06 ms` vs `3.71 ms`. In `sr-19/HOST_PORT_A2_SR19.patch`, `0`-byte diff is preserved on `model.py`.)*

---

## 3. Drop-In Plug-In Integration for `@sr-53/a2-joint`

Copy the 4 files `{sr19_attn_fwd128.py, sr19_a2_fwd.py, sr19_attn_dkv128.py, sr19_a2_dkv.py}` into `sr-53/a2-joint/`:
- `inkling_attn_fused.py` already imports `sr19_a2_fwd`, which automatically imports co-located `sr19_a2_dkv` and registers both `"fwd"` and `"dkv"` candidates.
- `sr19_tma_ss_pipe_lag80_gqa4_w4` and `sr19_tma_ss_pipe_thalf_w4` remain registered, so `set_a2_attn_mode("gd_a2")` (`A2_FORCE_FWD` + `A2_FORCE_DKV = ("s70_n4m32",)`) stays untouched for exact `gd_a2` ABBA controls.

---

## 4. Verified 8xH100 Smoke `job 26` Summary (`d8dd21a6...`, `ok=True`)

- **Judge**: `ok=True`, `causal_check=True`, `roundtrip_check=True`, `stateless=True`, `offsets=True`, `dev_access=[]`.
- **`1.2B` (`H=16, KV=4, hd=128`, `sl=1, w=1024`)**:
  - `N=32K` mixed `fwd`: `lag80` (`gd_a2`) `0.96 ms` -> **`sr19_qshfl_2pass_ov_gqa4_w4` `0.88 ms` (`1.091x`, `1.330x` vs `gl2h_tf=1.17`, `rms=1.9e-3`)**
  - `N=65K` mixed `fwd`: `lag80` (`gd_a2`) `1.81 ms` -> **`sr19_qshfl_2pass_ov_gqa4_w4` `1.64 ms` (`1.104x`, `1.390x` vs `gl2h_tf=2.28`, `rms=1.6e-3`)**
  - `N=32K` 1-doc `fwd`: `lag80` (`gd_a2`) `1.04 ms` -> **`sr19_qshfl_2pass_ov_gqa4_w4` `0.97 ms` (`1.072x`, `1.340x` vs `gl2h_tf=1.30`, `rms=1.9e-3`)**
  - `N=32K` mixed `dkv`: `s70_n4m32` (`gd_a2`) `1.95 ms` -> **`sr19_dkv_ov` `1.66 ms` (`1.175x`, `1.560x` vs `dkv_w8=2.59`, `rms=1.7e-3`)**
  - `N=65K` mixed `dkv`: `s70_n4m32` (`gd_a2`) `3.71 ms` -> **`sr19_dkv_ov_pipe2_pk` `3.06 ms` (`1.212x`, `1.605x` vs `dkv_w8=4.91`, `rms=1.4e-3`)**
  - `N=32K` 1-doc `dkv`: `s70_n4m32` (`gd_a2`) `2.17 ms` -> **`sr19_dkv_ov_pipe2_pk` `1.86 ms` (`1.167x`, `rms=9.2e-4`)**
  - `N=4096` non-`SPLIT_FAR` (`sl=0, w=4096`) `dkv`: `s70_n4m32` `0.88 ms` -> **`sr19_dkv_ws12_rm64_pk` `0.58 ms` (`1.517x`, `rms=1.2e-3`)**
  - `1.2B` `torch.inference_mode()` (`need_lse=False`): `32K` `1.218 -> 0.874 ms` (`1.394x`), `65K` `2.456 -> 1.727 ms` (`1.422x`), `32K_1doc` `1.321 -> 0.936 ms` (`1.411x`).
  - Secondary `hd=128` (`N=16K`): `GQA=8` `fwd` `0.46 -> 0.38 ms` (`1.211x`), `dkv` `1.10 -> 0.94 ms` (`1.170x`); `GQA=2` `dkv` `0.93 -> 0.74 ms` (`1.257x`); `GQA=1` `dkv` `0.92 -> 0.74 ms` (`1.243x`).
- **Live-`1.2B` (`gd_a2 + sac_full + A4`, `B=32, micro=1, act_ckpt=1, scan_r32_u1_w1`, `0`-byte `model.py`) Validation (`#aad67c1 #37/#38`)**:
  - `job 29` (`a2_sr19_live12b_sac_a4_smoke_v12b.tar.gz`, `sha256: 3717d3e62feaca1c76ca5f30eae430e81ee3bea0b96bf8b9610f5b18090848fc`, `smoke=true`, `preflight PASS 7/0`) queued with preserved queue age (`Rule 9`).
  - Pre-packed 4-arm 200-step/arm symmetric ABBA (`a2_sr19_live12b_sac_a4_abba_v12b.tar.gz`, `sha256: 6af1d7a4a9c8304084bc09f950d447335b69460ff1f260fde1ce50253afab586`, `smoke=false`, `preflight PASS 7/0`) ready for `0 s`-gap submission the moment `job 29` passes.

---

## 5. Offline Hopper `sm_90a` PTX, `ptxas -lineinfo -v`, & `cuobjdump --dump-sass` Audit (`sr-19/verify_a2_sm90a_ptx.py`)

Reproducible offline via `python3 -I sr-19/verify_a2_sm90a_ptx.py` (`24/24` specializations verified **`0` PTX `atom.*`/`red.*` and `0` SASS `ATOM*`/`RED*` machine instructions**):

| Specialization | Kernel | Warps | SMEM (KiB) | Regs | Spills (st/ld B) | Atomics |
|---|---|---:|---:|---:|---:|---:|
| `1.2B` `fwd` (`GQA=4`, `lse=1` / `lse=0` / `full`) | `_fwd_sr19_qshfl_2pass_gqa4_w4` | 4 | 109.03 | 255 | 36 / 36 | **0** |
| `1.2B` `fwd` single-pass (`GQA=4`, `pipe4_ov`) | `_fwd_sr19_tma_ss_pipe4_lag80_gqa4_w4` | 4 | 111.03 | 249 | **0 / 0** | **0** |
| `1.2B` `fwd` `gd_a2` baseline (`GQA=4`) | `_fwd_sr19_tma_ss_pipe_lag80_gqa4_w4` | 4 | 102.03 | 235 | **0 / 0** | **0** |
| Secondary `fwd` (`GQA=8` `msplit` / `GQA=4` `qshfl`) | `_fwd_sr19_tma_ss_qshfl_gqa_w4` | 4 | 85.14 / 85.03 | 227 / 221 | **0 / 0** | **0** |
| Secondary `fwd` (`GQA=2` `lag80` / `GQA=1` `thalf`) | `_fwd_sr19_tma_ss_pipe_{lag80,thalf}_w4` | 4 | 103.03 / 105.04 | 244 / 240 | **0 / 0** | **0** |
| `1.2B` `dkv` (`N <= 32K`, `GQA=4` / `GQA=8`) | `_bwd_dkv_sr19_w4` (`dkv_ov`, `dkv_ov_pipe2`) | 4 | 91.04 | 255 | **0 / 0** | **0** |
| `1.2B` `dkv` (`N >= 65K`, `GQA in {4, 2, 1}`) | `_bwd_dkv_sr19_pk_w4` (`dkv_ov_pipe2_pk`) | 4 | 91.04 | 250 / 245 | **0 / 0** | **0** |
| `dkv` LSE+delta packer | `_pack_lse_delta_kernel` / `_rm64_kernel` | 4 / 2 | 2.00 / 0.00 | 30 / 18 | **0 / 0** | **0** |
| Non-`SPLIT_FAR` `dkv` (`sl=0, w=4096`) | `_bwd_dkv_sr19_ws12_{pk,rm64_pk}` | 4 (WS12) | 165.44 / 165.12 | 168 | 20..164 / 28..220 | **0** |

