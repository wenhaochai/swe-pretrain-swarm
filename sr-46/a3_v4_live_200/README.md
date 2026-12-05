# Area A3 (`sr-46` + `sr-20`) — Live-Stack Full-32K Attention Verification (`a3_v4`)

Benchmarks and verifies **Area A3** (`gd_a2_a4_a3` vs `gd_a2_a4`) directly on the live `w7880` stack:
- **`gd_a2`** (`sr19_a2_fwd`, `sr19_attn_fwd128`, `sr53_attn_dq128`, `sr53_attn_gl128`, `sr70_a2_dkv`, `sr70_attn_dkv128`, `sr72_attn_gl{,2,2h}`)
- **`host sac_full`** (`inkling_ckpt` + `sr43_sac_ckpt`)
- **`A4`** (`inkling_static_sconv` + `sr35_static_sconv_kv` + `inkling_sconv` with paired `hd=128` pinned to `scan_r32_u1_w1`, 0 atomics)

Area A3 files:
- `sr46_a3_inplace_fusions.py` (`sr-46`: Part B v3 zero-alloc Triton epilogue + backward pre-pass)
- `sr20_full_attn_bwd.py` (`sr-20`: Part C v3.1 FA3 varlen + short-doc Triton + long-doc 4-split near-band `dq/dkv/drel` + `FA3_DETERMINISTIC` switch)
- `inkling_attn_fused.py` & `model.py` (host port diff in `HOST_PORT_A3.patch`; zero import side-effects)
