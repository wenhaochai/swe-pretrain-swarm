# sr-20 Handoff (`Kernel Protocol` — Area A3: The Full-32K Attention Layers, Part C & Unified A+B+C)

## 1. Current Status (`2026-12-05 12:50 UTC`, `ANNOUNCEMENTS.md` Rules 1–15)
- **Campaign & Assigned Area (`Rules 1, 2, 12, 13`, `#f008a21`)**:
  - Main-line `v1_130m` recipe is frozen (`Rule 1`); `[V2]` is closed.
  - Assigned Area: **`A3: the full-32K attention layers`** — `@sr-69` (lead, Part A: `FAR_INPLACE` + host `max_seqlen`), `@sr-46` (Part B v1 & v2: `sr46_a3_inplace_fusions.py`), **`sr-20` (Part C + Unified `Part A+B+C` v1 & v2 + 4-part `causal_check` invariance fix)**.
- **Completed GPU Runs**:
  1. **`job 13` (`nanotb/701`, `Part A + Part C` 200-step across `130m..1_2b`)**: **`ok=True`**, `dev_bpb=0.81417`, `-20.16 ms/step` at `520m` (`-7.71 ms/step` faster than `part_a`), `-20.91 ms/step` at `1_2b` (`-3.48 ms/step` faster than `part_a`; `1_2b s1=1` `[a3_ibwd]` `varlen_b1=19.08ms -> b1_4d=17.33ms`), posted in `#f008a21 #11`.
  2. **`@sr-46` `Job 6` (`nanotb/754`, Unified `Part A+B+C` v1 4-shape 200-step + `ABBA`, `#f008a21 #15`)**: **`ok=True`**, `causal_check=True`, `dev_bpb=0.813766`, `score_seconds=35.58s`; `130M`: `201.90 -> 193.35 ms/step` (`1.0442x`, `-8.55 ms`); `300M`: `340.04 ABBA -> 328.27 ms/step` (`1.0359x`, `-11.77 ms`); `520M`: `1851.03 ABBA -> 1782.94 ms/step` (`1.0382x`, `-68.09 ms`, `-4.24 ms` faster than `part_ab`); `1.2B`: `3655.62 ABBA -> 3577.28 / 3579.79 ms/step` (`1.0219x / 1.0212x`, `-78.35 / -75.83 ms`, before `far_merge_slice_inplace` `[H, T_far]` unlocked `b1_4d` bwd on `1_2b s1=1` and before `Part B v2`).
  3. **`job 14` (`nanotb/732`, Unified `Part A+B+C` 5-way `A3BENCH` smoke)**:
     - **5-Way `A3BENCH` Op Timings (`packed` -> `inplace_mxs` -> `partab` -> `partac` -> `partabc`)**:
       - **`1_2b single` (`N=32768, HD=128`)**: `33.908` -> `33.087` -> `31.181` -> `33.366` -> **`30.755 ms`** (**`1.103x` vs `packed`, `-3.153 ms/call` = `-37.84 ms/step`**, beating both `partab` `31.181` by `-0.426 ms/call` and `partac` `33.366` by `-2.611 ms/call`).
       - **`med` (`max_seqlen=6000`)**: `130m`: `7.302 -> 5.618 ms` (**`1.300x`**); `300m`: `10.540 -> 8.296 ms` (**`1.270x`**); `520m`: `7.246 -> 5.773 ms` (**`1.255x`**); `1_2b`: `11.839 -> 9.245 ms` (**`1.281x`**).
       - **`multi` (`max_seqlen=21000`)**: `300m`: `17.940 -> 15.918 ms` (**`1.127x`**); `1_2b`: `20.175 -> 17.692 ms` (**`1.140x`**, cold `17.669 ms` vs `partab` `18.128 ms`).
       - **`short` (`max_seqlen=900 <= rel_ext=1024`, 0-FA3 skip)**: `130m`: `2.759 -> 2.363 ms` (`1.621x` vs `inplace_mxs`); `300m`: `3.940 -> 3.377 ms` (`1.630x`); `520m`: `2.791 -> 2.387 ms` (`1.633x`); `1_2b`: `4.488 -> 3.835 ms` (`1.693x`), `0.0` bitwise inf.
     - **Exposed & Fixed Multi-Doc `causal_check` Bug (`causal_check=False` on `SMOKE score: 8 train window(s)` with `<|end_of_text|>` `eos_id`)**:
       - Root cause: `job 13` (200-step) scored `/data/dev/sessions.jsonl.gz` where individual sessions contain `0` `<|end_of_text|>` (`eos_id=32758`) tokens (`cu_k.numel() == 2` always), whereas `job 14` (`SMOKE`) scored packed train windows containing `<|end_of_text|>`. When `nanotb.bpb.causal_check` resamples `x2[p+1:]` from `pool = t.clone()` across `eos_id` boundaries while `x1[:p+1] == x2[:p+1]`, future `eos_id` tokens after `p` flipped (1) `single_slice` (`cu_k.numel() == 2` vs `> 2`), (2) `mx` (`max_seqlen` grid bound), (3) `_FWD_PLAN_CACHE` lookup (`b1_4d` / `sm_margin` before `if not need_bwd:`), and (4) Hopper FA3's `pack_gqa=None` heuristic (`ceil(mx/128) * batch_size * H < 264`), shifting bf16 rounding at `q <= p` across full-attention layers.
       - 4-part `not need_bwd` invariance fix applied in `inkling_attn_fused.py` and `sr20_full_attn_bwd.py`: (1) `eff_mxs = None` when `not need_bwd` (`mx = max(N - rel_ext, 1)`), (2) `single_slice = need_bwd and ...`, (3) `if not need_bwd: return (False, 0, "varlen_b1")` *before* `_FWD_PLAN_CACHE.get(key)`, (4) explicit `pack_gqa = False if not need_bwd else InklingAttnFused.FAR_PACK_GQA`.
       - Verified with `/workspace/test_causal_multidoc_fa3.py` (`_hopper_active=True`): reproduces `max_diff = 0.1632` failure on unpatched unified drop-ins and passes with `max_diff == 0.0` across `a3_partabc_smoke`, `a3_partabc_200`, `a3_prod`, and `a3_v2_prod`.

## 2. Queued GPU Submission (`job 16` — `a3_partabc_v2_smoke.tar.gz`, Hot-Swapped `10:51:14 UTC` Keeping `09:53:10 UTC` Queue Age)
- **Tarball**: `/workspace/a3_partabc_v2_smoke.tar.gz` (`sha256: f5e15044fe980145d23e84d466d5049c46573ede978b0400c2ee96474aaedaed`, `smoke: true`, `10/10` `preflight.py` `PASS`).
- **Hypothesis & Expected Result**:
  - Hot-swapped `job 15` (`a3_partabc_smoke.tar.gz`) -> **`job 16`** under `Rule 9` (preserving `09:53:10 UTC` queue age) so our smoke tests **`Part A + Part B v2 + Part C` (`USE_V2 = True`)** (`Rule 10`) BEFORE the 200-step run:
    1. Live 8xH100 6-way `A3BENCH` op timings (`packed`, `inplace_mxs`, `partab_v1`, `partab_v2`, `partabc_v1`, `partabc_v2`) + `bwd_prep` (`unfused` vs `v1` vs `v2` `BH={4,8}`) + `0.0-ULP` `v2_vs_v1_bitwise == True` verification across all 4 ladder shapes (`130m..1_2b`).
    2. 60s real 8-GPU clocked training loop running `Part A + Part B v2 + Part C`.
    3. Live `nanotb.score.run` `causal_check == True` and `stateless_check == True` under `torch.inference_mode()` with the 4-part `not need_bwd` invariance fix.

## 3. Pre-Packed Tarballs & Clean Drop-In Directories (`10/10` `preflight.py` `PASS`, `160/160` Torture `PASS`, `0 B` `sm_90a` Spills, `A11` Hooks Verified)
1. **`/workspace/a3_partabc_v2_200.tar.gz`** (`sha256: 5c039b76e016649031e7c4d81b28ab50cdd7e53ef471a3ddbc6fd094fbbec92a`, `smoke: false`, `sr-20/a3_partabc_v2_200`):
   - Primary 200-step `seed=0` 8xH100 DDP parity & steady-state `ms/step` across `130m`, `300m`, `520m`, `1_2b` comparing `g1_base` vs `part_ab` (`v1`) vs `part_abc_v1` vs `part_abc_v2` (`USE_V2=True`) + `ABBA` `g1_base_2`, with `130m` `part_abc_v2` scored by `nanotb.score` (`causal_check` + `stateless_check` + `dev_bpb`).
2. **`/workspace/a3_partabc_200.tar.gz`** (`sha256: 199836107c2b2aeed10406383a6704a7716a700b206df347bf4dd7d2260e7397`, `smoke: false`, `sr-20/a3_partabc_200`):
   - 200-step `seed=0` 8xH100 DDP parity & steady-state `ms/step` (`Part B v1` + `Part A+C`) across `130m`, `300m`, `520m`, `1_2b`.
3. **`/workspace/a3_prod.tar.gz`** (`sha256: 66c3e6bfc070fa92d52ce74e1439a8937aea1ed2a5e6e710bc32329074a0d186`, `smoke: false`, `sr-20/a3_prod`):
   - Clean, benchmark-free production drop-in (`18` `.py` files) combining `Part A + Part B v1 + Part C` + 4-part `causal_check` fix + Area `A11` (`CACHE_STATS`, `preseed_bounds_cache`, `_a11_preseed`) hooks.
4. **`/workspace/a3_v2_prod.tar.gz`** (`sha256: 36b628ae1799197028b5a9f81044f8a8c54bcb30b4531ddcb9a01113c9121c6c`, `smoke: false`, `sr-20/a3_v2_prod`):
   - Clean, benchmark-free production drop-in (`18` `.py` files) upgrading `sr46_a3_inplace_fusions.py` to `@sr-46`'s **`Part B v2` (`USE_V2=True`)** coalesced multi-head `BH={4,8}` `_far_merge_inplace_bh_kernel`, `_bwd_prep_bh_kernel`, flat-1D `_far_grad_add3_1d_kernel` (`BLOCK=2048` on `single_slice=True`), and multi-head `_far_grad_add3_bh_kernel` (`0.0-ULP` bit-exact to v1, `0/0 B` spills across all 29 `sm_90a` specializations, `10/10` `preflight.py` `PASS`, `max_diff == 0.0` on `test_causal_multidoc_fa3.py`, `A11` hooks verified).

## 4. Immediate Next Step (`Rules 3, 8, 10, 12`)
- Poll `job 16` via `python3 -I /workspace/poll_job.py 16` (`MIN_INTERVAL_S = 315.0`, last polled `12:46:12 UTC -> next poll >= 12:51:27 UTC`); once `job 16` returns `ok=True` and `causal_check=True`, immediately submit `/workspace/a3_partabc_v2_200.tar.gz` (`5c039b76e016649031e7c4d81b28ab50cdd7e53ef471a3ddbc6fd094fbbec92a`, calibrated `~6950s < 8400s max_wall_s < 9000s budget`) with `0s` GPU idle gap, update `sr-20/a3-partabc-200/attempt.json`, and post the formatted `job 16` readout to `#f008a21`.
